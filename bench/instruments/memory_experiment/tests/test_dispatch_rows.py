"""Dispatch regressions: generated stores and the fake command line only."""
import contextlib
import json
import os
import re
import shlex
import sys
from types import SimpleNamespace

import pytest

from bench.instruments.memory_experiment import chain, claude_route, marks, prompt, reader, run
from bench.instruments.memory_experiment.tests import test_route as fixtures
from bench.instruments.memory_experiment.tests.test_route import fake, login, session_of, records_of

built = fixtures.built
places = fixtures.places


@pytest.fixture(autouse=True)
def isolated_cli_home(monkeypatch, tmp_path):
    home = tmp_path / "cli-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home))


def still_hermetic(tmp_path):
    """After a scoped patch ends: the test's own HOME and HERMES_HOME are still in, and the real home and the real
    temp folder still refuse (``hermetic``): a continued call can never reach the shell's own home."""
    home = str(tmp_path / "cli-home")
    assert os.environ.get("HOME") == home and os.environ.get("HERMES_HOME") == home
    for name in ("password_home", "system_temp"):
        with pytest.raises(AssertionError, match="a test reached for a real folder"):
            getattr(claude_route, name)()


@pytest.mark.parametrize("mode", ["provider", "provider_status", "status_only", "terminal", "retry_ok", "retry_timeout",
                                  "retry_exit", "rejected_ok", "rejected_exit"])
@pytest.mark.parametrize("kind", ["reader", "judge"])
def test_provider_shapes(built, tmp_path, places, monkeypatch, mode, kind):
    monkeypatch.setattr(claude_route, "STOP_GRACE", (0.1, 0.1))
    rule = {"mode": mode, "steps": []}
    seconds = 6 if mode == "retry_timeout" else 60  # only that one waits for its end; starting the program alone may take 2 s
    def call():
        if kind == "reader":
            return session_of(tmp_path, places, built, [rule], seconds=seconds)[0]
        judge = claude_route.ClaudeJudge(login(fake(tmp_path, judge_rules=[rule]), places))
        mark = judge.mark({"question": "q", "expected": "e", "stale": "", "reply": "r",
                           "marks": list(marks.MARKS)}, seconds=seconds)
        return mark, judge.last
    if mode == "provider":  # an error result that names no cause: the session's failure (II, unknown)
        if kind == "reader":
            assert call()[0] == "route error"
        else:
            with pytest.raises(claude_route.RouteError):
                call()
    elif mode.endswith("ok"):
        got = call()
        assert got[0] == ("reply" if kind == "reader" else "right")
        usage = got[3] if kind == "reader" else got[1]["usage"]
        if kind == "judge":
            assert chain.judge_counts(got[1])["judge_retries"] == usage["retries"]
        assert usage["retries"] == (3 if mode == "retry_ok" else 0)
    else:
        with pytest.raises(reader.ProviderStop) as stop:
            call()
        assert "same command" in str(stop.value)
        if mode.startswith("retry"):
            assert stop.value.details["error"] == "rate_limit"
            assert stop.value.details["reset"] == 1800000000
        assert stop.value.details.get("status") == (429 if mode.startswith("retry") or mode in ("provider_status", "status_only") else None)


@pytest.mark.parametrize("fault", ["proof", "bad_lines", "bad_bytes", "none"])
def test_provider_order(fault):
    child = SimpleNamespace(events=[{"type": "result", "subtype": "success", "is_error": True, "api_error_status": 429}],
                            timed_out=True, cancelled=False, crashed=None, failed=None, artifact_error=False,
                            undelivered=False, bad_lines=int(fault == "bad_lines"), bad_bytes=int(fault == "bad_bytes"))
    state = {"proof": "failed proof" if fault == "proof" else None, "gate": []}
    got = claude_route.ClaudeReader.outcome(None, state, child, child.events[0], False, 0)
    assert got[0] == ("provider stop" if fault == "none" else "timeout")


@pytest.mark.parametrize("kind", ["reader", "control", "judge"])
def test_chain_provider_stop_and_continue(built, tmp_path, places, monkeypatch, capsys, kind):
    rules = [{"if": prompt.CONTROL, "steps": [{"reply": "2026-01-01"}]}, {"steps": [{"reply": "row 9"}]}]
    rules[0 if kind == "control" else 1].update({"mode": "provider_status"} if kind != "judge" else {})
    program = fake(tmp_path, rules, [{"mode": "provider_status", "steps": []}])
    account = login(program, places)
    route = claude_route.ClaudeReader(account)
    judge = claude_route.ClaudeJudge(account) if kind == "judge" else marks.ScriptedJudge()
    out = tmp_path / "run"
    monkeypatch.setattr(run, "READERS", {"claude-p": lambda *_: route})
    monkeypatch.setattr(run, "JUDGES", {judge.name: lambda *_: judge})
    args = ["chain", "--built", str(built.base / "built"), "--cases", str(built.path), "--out", str(out),
            "--reader", "claude-p", "--judge", judge.name]
    assert run.main(args) == 75
    captured = capsys.readouterr()
    assert not captured.out and len(captured.err.splitlines()) == 1 and "429" in captured.err
    assert not (out / chain.PUBLIC).exists()  # III: no public record at a stop
    audit = chain.load(out / chain.PRIVATE / "audit.json")
    assert audit["provider_stops"] == {k: int(k == kind) for k in chain.KINDS_OF_SESSION}
    if kind == "reader":
        assert not list((out / chain.PRIVATE / chain.CASES).glob("case-*.json"))
    for rule in rules:
        rule.pop("mode", None)
    fake(tmp_path, rules, [{"steps": [{"reply": "wrong"}]}])
    assert run.main(args) == 0
    record = chain.load(out / chain.PUBLIC)
    assert record["complete"] and record["provider_stops"] == {k: int(k == kind) for k in chain.KINDS_OF_SESSION}
    assert record["last_provider_stop"] == {"status": 429}
    assert record["sessions_started"][kind] == record["sessions_counted"][kind] + 1
    raw = json.dumps(record)
    assert str(tmp_path) not in raw and "row 9" not in raw
    assert all(e.get("outcome") != "provider stop" for c in record["cases"] for e in c["arms"].values())


def test_failed_judging_repeated_without_reader(built, tmp_path, places, monkeypatch):
    program = fake(tmp_path, [{"steps": [{"reply": "row 9"}]}], [{"steps": [{"reply": "invalid"}]}])
    route = claude_route.ClaudeReader(login(program, places))
    judge = claude_route.ClaudeJudge(route.account)
    out = tmp_path / "run"
    def invoke():
        return chain.chain(built.base / "built", built.path, out, route, judge)
    first = invoke()
    failures = sum(e.get("outcome") == "judge error" for c in first["cases"] for e in c["arms"].values())
    assert failures
    original = chain.load(out / chain.PRIVATE / chain.CASES / "case-0.json")
    second = invoke()
    assert second["judgings_repeated"] == failures
    fake(tmp_path, [{"steps": [{"reply": "must not run"}]}], [{"steps": [{"reply": "wrong"}]}])
    before = len([r for r in records_of(program) if "--mcp-config" in r["args"]])
    third = invoke()
    assert third["judgings_repeated"] == 2 * failures
    assert len([r for r in records_of(program) if "--mcp-config" in r["args"]]) == before
    saved = chain.load(out / chain.PRIVATE / chain.CASES / "case-0.json")
    assert {a: (v["id"], v["reply"]) for a, v in saved["arms"].items()} == {
        a: (v["id"], v["reply"]) for a, v in original["arms"].items()}
    assert all(e.get("outcome") == "reply" for c in third["cases"] for e in c["arms"].values() if e.get("by") == "judge")
    assert "judge error" not in chain.reading(out)
    assert invoke() == third


@pytest.mark.parametrize("bad", ["invalid", "person-key"])
def test_read_refuses_bad_folder(tmp_path, monkeypatch, capsys, bad):
    out = tmp_path / "run"
    (out / chain.PRIVATE).mkdir(parents=True)
    if bad == "invalid":
        chain.write(out / chain.PRIVATE / "invalid.json", {})
    monkeypatch.setattr(chain.read, "load_public", lambda *_: {})
    import bench.instruments.memory_experiment.reading as reading
    monkeypatch.setattr(reading, "render", lambda *_: pytest.fail("rendered a refused folder"))
    args = ["read", "--out", str(out)]
    if bad == "person-key":
        args += ["--person", str(tmp_path / "filled")]
    assert run.main(args) != 0
    got = capsys.readouterr()
    assert not got.out and len(got.err.splitlines()) == 1
    assert ("invalid" if bad == "invalid" else "person's key is missing") in got.err
    assert "FileNotFoundError" not in got.err


def test_provider_evidence_uses_only_documented_fields():
    retry = {"type": "system", "subtype": "api_retry", "attempt": 4, "error_status": None, "no_response": True,
             "error": "unknown", "usage_limit": {"resets_at": 1234}}
    child = SimpleNamespace(events=[retry])
    assert claude_route.provider_failure(child).details == {"error": "unknown", "reset": 1234}
    assert not claude_route._hook(retry) and not claude_route._compacting(retry)
    child.events.append({**retry, "attempt": 2})
    assert claude_route.retries(child) == 4
    output = {"type": "assistant", "message": {"content": [{"type": "text", "text": "reply"}]}}
    child.events.append(output)
    assert claude_route.provider_failure(child) is None
    child.events.append({"type": "assistant", "error": "rate_limit", "message": {
        "content": [{"type": "text", "text": "private error"}], "usage": {"output_tokens_details": None}}})
    child.events.append(retry)
    assert claude_route.provider_failure(child).details["error"] == "unknown"
    child.events = [{"type": "result", "subtype": "success", "is_error": True,
                     "result": "private error", "error": "rate_limit"}]
    assert claude_route.classify(child) == ("unknown", {})  # a result's own "error" field is not a listed source
    child.events = [{"type": "assistant", "error": "undocumented", "message": {"content": []}}]
    assert claude_route.provider_failure(child) is None


def _result(**fields):
    return {"type": "result", "subtype": "success", "is_error": True, **fields}


@pytest.mark.parametrize(("events", "kind"), [
    *[([_result(api_error_status=status)], "provider") for status in (401, 403, 429, 500, 529, 599)],
    *[([_result(api_error_status=status)], "session") for status in (400, 404, 413, 422)],
    *[([{"type": "assistant", "error": word, "message": {"content": []}}, _result()], "provider")
      for word in sorted(claude_route.CAUSES["provider"]["error"])],
    *[([{"type": "assistant", "error": word, "message": {"content": []}}, _result()], "session")
      for word in sorted(claude_route.CAUSES["session"]["error"])],
    ([_result(terminal_reason="api_error")], "provider"),
    ([_result(terminal_reason="api_error"), ], "provider"),
    ([{"type": "assistant", "error": "invalid_request", "message": {"content": []}},
      _result(terminal_reason="api_error")], "session"),
    ([_result(terminal_reason="prompt_too_long")], "session"),
    ([{"type": "system", "subtype": "api_retry", "error_status": 429, "error": "rate_limit"},
      {"type": "result", "subtype": "error_max_turns", "is_error": True}], "session"),
    ([{"type": "system", "subtype": "api_retry", "error_status": 529, "error": "overloaded"}, _result()], "provider"),
    ([{"type": "rate_limit_event", "rate_limit_info": {"status": "rejected"}}, _result()], "provider"),
    ([{"type": "assistant", "error": "rate_limit", "message": {"content": [{"type": "text", "text": "x"}]}}],
     "provider"),
    ([{"type": "assistant", "error": "max_output_tokens", "message": {"content": [{"type": "text", "text": "x"}]}}],
     "session"),
    ([_result()], "unknown"),
    ([{"type": "result", "subtype": "success", "is_error": False}], None),
])
def test_one_table_names_every_documented_cause(events, kind):
    """II: a stop only for a named provider cause, the session's own failure for a session cause (never done again),
    and an error result naming neither is "unknown"."""
    child = SimpleNamespace(events=events)
    assert claude_route.classify(child)[0] == kind
    assert (claude_route.provider_failure(child) is not None) == (kind == "provider")


@pytest.mark.parametrize("kind", ["reader", "judge"])
def test_three_unknown_error_results_in_a_row_stop_the_run(built, tmp_path, places, monkeypatch, kind):
    """II: an unknown error result fails its session; the third in a row stops the run (a bound on loss)."""
    rule = {"mode": "provider", "steps": []}
    account = login(fake(tmp_path, [rule], [rule]), places)

    def call():
        if kind == "reader":
            return session_of(tmp_path, places, built, [rule], route=claude_route.ClaudeReader(account))[0][0]
        with pytest.raises(claude_route.RouteError):
            claude_route.ClaudeJudge(account).mark({"question": "q", "expected": "e", "stale": "", "reply": "r",
                                                    "marks": list(marks.MARKS)})
        return "route error"

    assert [call(), call()] == ["route error", "route error"]
    with pytest.raises(reader.ProviderStop) as stop:
        call()
    assert stop.value.details["error"] == "unknown"
    assert call() == "route error"  # the count starts again after a stop


def test_a_repeated_judging_overwrites_nothing(built, tmp_path, places, monkeypatch):
    """III: every judging keeps its record; tokens and sessions counted come from all of them; the reply, a valid
    mark, the blind ids and the person sheet with its binding stay as a filled sheet left them."""
    program = fake(tmp_path, [{"steps": [{"reply": "row 9"}]}], [{"steps": [{"reply": "wrong"}]}])
    route = claude_route.ClaudeReader(login(program, places))
    judge = claude_route.ClaudeJudge(route.account)
    out, private = tmp_path / "run", tmp_path / "run" / chain.PRIVATE
    real, failed = judge.mark, []

    def first(item):  # one judging fails after the provider reported its usage
        if not failed:
            failed.append(item["id"])
            judge.last = {"usage": {"input_tokens": 123, "output_tokens": 4, "retries": 2}, "seconds": 1.0}
            raise claude_route.RouteError("synthetic judging failure")
        return real(item)

    monkeypatch.setattr(judge, "mark", first)
    one = chain.chain(built.base / "built", built.path, out, route, judge)
    sheet = (private / "person-sheet.jsonl").read_text(encoding="utf-8")
    binding = chain.load(private / "person-source.json")
    ids = set(chain.load(private / "person-key.json"))
    arm = next(a for a, v in one["cases"][0]["arms"].items() if v.get("outcome") == "judge error")
    valid = {a: (v.get("mark"), v.get("by")) for a, v in one["cases"][0]["arms"].items() if a != arm}

    def before_usage(item):  # the repeat fails before any usage is reported
        raise OSError("synthetic failure before launch")

    monkeypatch.setattr(judge, "mark", before_usage)
    two = chain.chain(built.base / "built", built.path, out, route, judge)
    assert two["cases"][0]["arms"][arm]["judge_input_tokens"] == 123
    assert two["sessions_counted"]["judge"] == one["sessions_counted"]["judge"]
    monkeypatch.setattr(judge, "mark", real)
    three = chain.chain(built.base / "built", built.path, out, route, judge)
    entry = three["cases"][0]["arms"][arm]
    assert entry["outcome"] == "reply" and entry["mark"] == "wrong" and entry["judge_input_tokens"] > 123
    assert three["sessions_counted"]["judge"] == one["sessions_counted"]["judge"] + 1
    assert {a: (v.get("mark"), v.get("by")) for a, v in three["cases"][0]["arms"].items() if a != arm} == valid
    assert (private / "person-sheet.jsonl").read_text(encoding="utf-8") == sheet
    assert chain.load(private / "person-source.json") == binding and set(chain.load(private / "person-key.json")) == ids
    judged = chain.load(private / chain.JUDGED)[failed[0]]
    assert [a.get("cause") is not None for a in judged["earlier"]] == [True, True] and "cause" not in judged


_OUT = {"type": "assistant", "message": {"content": [{"type": "text", "text": "an answer"}]}}
_RECOVERED = {"type": "system", "subtype": "api_retry", "attempt": 1, "error_status": 429, "error": "rate_limit"}
_NO_RESPONSE = [{"type": "system", "subtype": "api_retry", "attempt": n, "error_status": None, "no_response": True,
                 "error": "unknown"} for n in (1, 2, 3)]


@pytest.mark.parametrize(("events", "kind"), [
    ([_RECOVERED, _OUT, _result(terminal_reason="model_error", stop_reason="refusal")], "session"),
    ([_RECOVERED, _OUT, _result(stop_reason="max_tokens")], "session"),
    ([_RECOVERED, _OUT, _result(terminal_reason="prompt_too_long")], "session"),
    ([_RECOVERED, _OUT, _result()], "unknown"),
    ([{"type": "rate_limit_event", "rate_limit_info": {"status": "rejected"}}, _OUT, _result()], "unknown"),
    ([_OUT, *_NO_RESPONSE, _result()], "provider"),
    ([_OUT, *_NO_RESPONSE, {"type": "result", "subtype": "error_during_execution", "is_error": True}], "provider"),
    ([*_NO_RESPONSE, _OUT, _result()], "unknown"),
    ([_OUT, *_NO_RESPONSE, _result(api_error_status=400)], "session"),
])
def test_only_evidence_after_the_last_output_counts(events, kind):
    """Fix2 II: a provider failure counts only after the model's last output (one the command line recovered from
    says nothing), retries there that name no session cause are the provider's, and a session cause fails the
    session."""
    child = SimpleNamespace(events=events)
    assert claude_route.classify(child)[0] == kind
    assert (claude_route.provider_failure(child) is not None) == (kind == "provider")


@pytest.mark.parametrize("cause", [{"api_error_status": 400}, {"terminal_reason": "prompt_too_long"},
                                   {"api_error_status": 422, "stop_reason": "end_turn"}])
def test_a_session_cause_fails_the_session_whatever_its_end(built, tmp_path, places, cause):
    """Fix2 II: a result that names a session cause is a failed session even with a reply and an ordinary end;
    through the whole route, and never a stop."""
    rules = [{"steps": [{"reply": "Row 1.", "result": cause}]}]
    (outcome, reply, _, counts, log), _, _ = session_of(tmp_path, places, built, rules)
    assert outcome == "route error" and reply is None and counts["sessions"] == 1


@pytest.mark.parametrize("odd", [{"api_error_status": {"code": 429}}, {"api_error_status": "429"},
                                 {"api_error_status": [400]}, {"terminal_reason": {"kind": "api_error"}},
                                 {"stop_reason": ["refusal"]}])
def test_a_field_of_an_unexpected_type_is_unknown(built, tmp_path, places, odd):
    """Fix2 II: a status that is not a number, or any field of an unexpected type, is "unknown", never an exception;
    the session keeps its tokens and its count."""
    events = [{"type": "assistant", "error": ["rate_limit"], "message": "not an object"},
              {"type": "rate_limit_event", "rate_limit_info": "rejected"},
              {"type": "system", "subtype": "api_retry", "error_status": {"x": 1}, "error": {"y": 2},
               "usage_limit": 5},
              {"type": "result", "subtype": "success", "is_error": True, **odd}]
    assert claude_route.classify(SimpleNamespace(events=events))[0] in ("unknown", "provider")
    rules = [{"steps": [{"reply": "Row 1.", "result": {"is_error": True, **odd}}]}]
    (outcome, _, _, counts, _), _, _ = session_of(tmp_path, places, built, rules)
    assert outcome == "route error" and counts["sessions"] == 1 and counts["output_tokens"] > 0


@pytest.mark.parametrize("between", ["launch failure", "unsound streams"])
def test_the_unknown_streak_counts_only_error_results_of_sound_streams(built, tmp_path, places, monkeypatch, between):
    """Fix2 II: the streak counts error results from sound streams only and resets on every other outcome, a
    launch failure included."""
    rule = {"mode": "provider", "steps": []}
    unsound = {"steps": [{"event": {"type": "system", "subtype": "hook_started"}},  # a hook: the stream is not sound
                         {"reply": "", "result": {"is_error": True}}]}
    account = login(fake(tmp_path, [rule], [rule]), places)
    route = claude_route.ClaudeReader(account)

    def call(rules):
        return session_of(tmp_path, places, built, rules, route=route)[0][0]

    if between == "launch failure":
        assert [call([rule]), call([rule])] == ["route error", "route error"]
        real = claude_route.Child.__init__

        def refused(*args, **kwargs):
            raise OSError("synthetic launch failure")

        monkeypatch.setattr(claude_route.Child, "__init__", refused)
        assert call([rule]) == "route error"
        monkeypatch.setattr(claude_route.Child, "__init__", real)
        assert [call([rule]), call([rule])] == ["route error", "route error"]
    else:
        assert [call([unsound]) for _ in range(4)] == ["route error"] * 4
        assert [call([rule]), call([rule])] == ["route error", "route error"]
    with pytest.raises(reader.ProviderStop):
        call([rule])


@pytest.mark.parametrize("stop", ["provider", "interrupt"])
def test_what_ran_in_a_case_cut_off_is_counted_apart(built, tmp_path, places, monkeypatch, stop):
    """Fix2 III: when a stop cuts a case off, its finished sessions are kept in the private audit and the public
    record counts them apart (sessions and the provider's tokens by kind, discarded outcomes by outcome); the
    totals for comparing arms count the case done again once, and nothing that ran is uncounted."""
    program = fake(tmp_path, [{"if": prompt.CONTROL, "steps": [{"reply": "2026-01-01"}]},
                              {"steps": [{"reply": "row 9"}]}], [{"steps": [{"reply": "wrong"}]}])
    route = claude_route.ClaudeReader(login(program, places))
    judge = claude_route.ClaudeJudge(route.account)
    out = tmp_path / "run"
    real, calls = reader.ask_session, []

    def cut(*args, **kwargs):  # the third reader session: a provider stop after it ran, or an interrupt
        calls.append(True)
        if len(calls) == 3:
            if stop == "interrupt":
                raise KeyboardInterrupt
            error = reader.ProviderStop({"status": 429})
            error.usage = {"input_tokens": 7, "cached_tokens": 0, "output_tokens": 1, "retries": 2}
            raise error
        return real(*args, **kwargs)

    monkeypatch.setattr(reader, "ask_session", cut)
    with pytest.raises(reader.ProviderStop if stop == "provider" else KeyboardInterrupt):
        chain.chain(built.base / "built", built.path, out, route, judge)
    kept = chain.load(out / chain.PRIVATE / "abandoned.json")
    assert [item["entry"]["outcome"] for item in kept] == ["reply", "reply", *(["provider stop"] if stop == "provider"
                                                                              else [])]
    monkeypatch.setattr(reader, "ask_session", real)
    record = chain.chain(built.base / "built", built.path, out, route, judge)
    abandoned = record["abandoned"]
    assert abandoned["sessions"] == {"reader": 2 + (stop == "provider"), "control": 0, "judge": 0}
    assert abandoned["outcomes"] == {"reply": 2, **({"provider stop": 1} if stop == "provider" else {})}
    assert abandoned["tokens"]["reader"]["input_tokens"] == sum(item["entry"]["input_tokens"] for item in kept) > 7
    assert record["sessions_started"]["reader"] == record["sessions_counted"]["reader"] + 3
    assert all(len(c["arms"]) == len(prompt.ARMS) for c in record["cases"] if c.get("arms"))


def test_the_person_sheet_is_drawn_from_the_replies(built, tmp_path, places, monkeypatch):
    """Fix2 III: a judging's failure or repetition never changes which replies are on the person's sheet: when every
    first judging fails and every repetition succeeds, the sheet holds what working judgings would have given."""
    import math

    program = fake(tmp_path, [{"if": prompt.CONTROL, "steps": [{"reply": "2026-01-01"}]},
                              {"steps": [{"reply": "row 9"}]}], [{"steps": [{"reply": "wrong"}]}])
    route = claude_route.ClaudeReader(login(program, places))
    judge = claude_route.ClaudeJudge(route.account)
    out, private = tmp_path / "run", tmp_path / "run" / chain.PRIVATE
    real = judge.mark

    def failing(item):
        raise claude_route.RouteError("synthetic judging failure")

    monkeypatch.setattr(judge, "mark", failing)
    first = chain.chain(built.base / "built", built.path, out, route, judge)
    replies = sum(e.get("outcome") in ("reply", "judge error") for c in first["cases"] for e in c["arms"].values())
    assert replies and all(e.get("outcome") != "reply" for c in first["cases"] for e in c["arms"].values())
    monkeypatch.setattr(judge, "mark", real)
    second = chain.chain(built.base / "built", built.path, out, route, judge)
    assert second["drawn_for_person"] == math.ceil(replies / 10) == first["drawn_for_person"]
    key = chain.load(private / "person-key.json")
    assert all(second["cases"][e["case"]]["arms"][e["arm"]]["outcome"] == "reply" for e in key.values())
    assert all(e["by"] == "judge" and e["mark"] == "wrong" for e in key.values() if e["by"] != "code")


_REFUSED = {"type": "assistant", "message": {"content": [{"type": "text", "text": "no"}], "stop_reason": "refusal"}}


@pytest.mark.parametrize("events", [[_REFUSED, _RECOVERED, _result(api_error_status=429)], [_REFUSED, _RECOVERED]])
def test_the_last_output_decides_first(events):
    """Fix3 3: when the model's last output carries a cause of the session's own (a refusal), the session failed,
    even if a provider error follows it."""
    child = SimpleNamespace(events=events)
    assert claude_route.classify(child)[0] == "session" and claude_route.provider_failure(child) is None


@pytest.mark.parametrize("odd", [{"is_error": []}, {"terminal_reason": {}}, {"subtype": 1},
                                 {"api_error_status": "200"}])
def test_a_result_field_of_a_wrong_type_makes_the_stream_unsound(built, tmp_path, places, odd):
    """Fix3 4: a result field of a wrong type makes the stream unsound: a failed session, never a reply; it keeps
    its tokens and its count."""
    rules = [{"steps": [{"reply": "Row 1.", "result": odd}]}]
    (outcome, reply, _, counts, log), _, _ = session_of(tmp_path, places, built, rules)
    assert outcome == "route error" and reply is None and counts["sessions"] == 1 and counts["output_tokens"] > 0
    assert any("wrong type" in str(entry.get("cause")) for entry in log)


def test_a_named_provider_stop_starts_the_unknown_streak_again(built, tmp_path, places):
    """Fix3 6: the "unknown" streak starts again at every stop, a named provider stop included."""
    unknown, named = {"mode": "provider", "steps": []}, {"mode": "provider_status", "steps": []}
    route = claude_route.ClaudeReader(login(fake(tmp_path, [unknown]), places))

    def call(rule):
        return session_of(tmp_path, places, built, [rule], route=route)[0][0]

    assert [call(unknown), call(unknown)] == ["route error", "route error"]
    with pytest.raises(reader.ProviderStop):
        call(named)
    assert [call(unknown), call(unknown)] == ["route error", "route error"]
    with pytest.raises(reader.ProviderStop):
        call(unknown)


@pytest.mark.parametrize("kind", ["reader", "control", "judge"])
def test_a_session_ended_by_an_interrupt_is_counted_apart(built, tmp_path, places, monkeypatch, kind):
    """Fix3 2: the session in work, or just finished, when an interrupt is handled goes to ``abandoned``; after the
    interrupt and a continued run, started = counted + abandoned for readers, controls and judgings."""
    import signal
    import threading
    import time

    program = fake(tmp_path, [{"if": prompt.CONTROL, "steps": [{"reply": "2026-01-01"}]},
                              {"steps": [{"reply": "row 9"}]}], [{"steps": [{"reply": "wrong"}]}])
    route = claude_route.ClaudeReader(login(program, places))
    judge = claude_route.ClaudeJudge(route.account)
    out, main, sent = tmp_path / "run", threading.main_thread(), []
    real_session, real_run_child = claude_route.ClaudeReader.session, claude_route.ClaudeJudge.run_child

    def session(self, shown, *args):  # in the worker: the session ends, then the interrupt comes
        got = real_session(self, shown, *args)
        if not sent and (prompt.CONTROL in shown.user) == (kind == "control"):
            sent.append(True)
            signal.pthread_kill(main.ident, signal.SIGINT)
            time.sleep(0.2)
        return got

    def run_child(self, *args, **kwargs):  # the judge, on the main thread
        got = real_run_child(self, *args, **kwargs)
        if not sent:
            sent.append(True)
            signal.raise_signal(signal.SIGINT)
        return got

    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):  # only these patches end here
        if kind == "judge":
            m.setattr(claude_route.ClaudeJudge, "run_child", run_child)
        else:
            m.setattr(claude_route.ClaudeReader, "session", session)
        chain.chain(built.base / "built", built.path, out, route, judge)
    still_hermetic(tmp_path)
    fake(tmp_path, [{"if": prompt.CONTROL, "steps": [{"reply": "2026-01-01"}]},
                    {"steps": [{"reply": "row 9"}]}], [{"steps": [{"reply": "wrong"}]}])
    record = chain.chain(built.base / "built", built.path, out, route, judge)
    assert sent and record["abandoned"]["sessions"][kind] >= 1
    for name in chain.KINDS_OF_SESSION:
        assert record["sessions_started"][name] == record["sessions_counted"][name] + \
            record["abandoned"]["sessions"][name], name


@pytest.mark.parametrize("odd", [{"stop_reason": []}, {"result": 5}, {"usage": []}])
def test_any_result_field_of_a_wrong_type_is_unsound_beside_a_provider_status(built, tmp_path, places, odd):
    """Fix4 2: one type check of every result field the route reads, ``stop_reason`` included: a wrong type makes
    the stream unsound whatever else the result carries; beside status 429 it is a failed session, not a stop."""
    rules = [{"steps": [{"reply": "", "result": {"is_error": True, "api_error_status": 429, **odd}}]}]
    (outcome, reply, _, counts, log), _, _ = session_of(tmp_path, places, built, rules)
    assert outcome == "route error" and reply is None and counts["sessions"] == 1
    assert any("wrong type" in str(entry.get("cause")) for entry in log)


def test_a_session_stopped_by_its_provider_when_an_interrupt_is_handled_is_counted(built, tmp_path, places,
                                                                                    monkeypatch):
    """Fix4 1: an interrupt that arrives after a reader session ended with status 429 and before the main thread
    looked at it: that session goes to ``abandoned``; after a continue, started = counted + abandoned."""
    import signal
    import threading
    import time

    program = fake(tmp_path, [{"if": prompt.CONTROL, "steps": [{"reply": "2026-01-01"}]},
                              {"mode": "provider_status", "steps": []}], [{"steps": [{"reply": "wrong"}]}])
    route = claude_route.ClaudeReader(login(program, places))
    judge = claude_route.ClaudeJudge(route.account)
    out, main, sent = tmp_path / "run", threading.main_thread(), []
    real_session = claude_route.ClaudeReader.session

    def session(self, *args):
        try:
            return real_session(self, *args)
        except reader.ProviderStop:
            if not sent:
                sent.append(True)
                signal.pthread_kill(main.ident, signal.SIGINT)
                time.sleep(0.3)  # the main thread counts it before the worker is done
            raise

    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(claude_route.ClaudeReader, "session", session)
        chain.chain(built.base / "built", built.path, out, route, judge)
    still_hermetic(tmp_path)
    fake(tmp_path, [{"if": prompt.CONTROL, "steps": [{"reply": "2026-01-01"}]}, {"steps": [{"reply": "row 9"}]}],
         [{"steps": [{"reply": "wrong"}]}])
    record = chain.chain(built.base / "built", built.path, out, route, judge)
    assert sent and record["abandoned"]["outcomes"].get("provider stop") == 1
    for name in chain.KINDS_OF_SESSION:
        assert record["sessions_started"][name] == record["sessions_counted"][name] + \
            record["abandoned"]["sessions"][name], name


_RETRY_429 = {"type": "system", "subtype": "api_retry", "attempt": 1, "error_status": 429, "error": "rate_limit"}


@pytest.mark.parametrize("event", [{**_RETRY_429, "usage_limit": []}, {**_RETRY_429, "error_status": {}},
                                   {"type": "rate_limit_event", "rate_limit_info": []}])
def test_a_read_field_of_a_wrong_type_on_any_event_is_unsound(built, tmp_path, places, event):
    """Fix5: every field the route reads, of every event kind, goes through the one typed accessor: a wrong type on
    an ``api_retry`` or rate-limit event beside status 429 makes the stream unsound (a failed session that keeps its
    count), never a provider stop."""
    rules = [{"steps": [{"event": event}, {"reply": "", "result": {"is_error": True, "api_error_status": 429}}]}]
    (outcome, reply, _, counts, log), _, _ = session_of(tmp_path, places, built, rules)
    assert outcome == "route error" and reply is None and counts["sessions"] == 1
    assert any("wrong type" in str(entry.get("cause")) for entry in log)


def test_thinking_tokens_is_a_known_event(built, tmp_path, places):
    """Fix5: the command line's ``system/thinking_tokens`` event (seen live) is neither a hook nor a compaction nor
    unsound, and names no failure."""
    event = {"type": "system", "subtype": "thinking_tokens", "estimated_tokens": 40, "estimated_tokens_delta": 8}
    assert not claude_route._hook(event) and not claude_route._compacting(event) and not claude_route.mistyped(event)
    assert claude_route.classify(SimpleNamespace(events=[event]))[0] is None
    (outcome, reply, *_), _, _ = session_of(tmp_path, places, built, [{"steps": [{"event": event}, {"reply": "Row 1."}]}])
    assert outcome == "reply" and reply == "Row 1."


def test_decisions_read_events_only_through_the_typed_accessor():
    """Fix5, by construction: the functions that decide an outcome, a cause, a count or a stop's details read no field
    of an event except through ``claude_route.field``: no ``.get(`` and no subscript by a constant there (the only
    receivers allowed are named: the cause table, the bad stops, the first request's usage, which is the route's own
    read of the stream, and the counts already read through ``field``); in the reader's order of decisions and the judge's mark, no direct read of a field
    named in ``FIELDS``."""
    import ast
    import inspect
    import textwrap

    declared = {name for table in claude_route.FIELDS.values() for key in table
                for name in (key if isinstance(key, tuple) else (key,))}

    def reads(function, nested=True):
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
        body = tree.body[0]
        nodes = ast.walk(body) if nested else [n for stmt in body.body for n in _direct(stmt)]
        for node in nodes:
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get":
                yield ast.unparse(node.func.value), (ast.unparse(node.args[0]) if node.args else "")
            elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load) and \
                    isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                yield ast.unparse(node.value), repr(node.slice.value)

    allowed = {"CAUSES", "BAD_STOPS", "first", "numbers"}  # ``numbers``: values already read through ``field``
    assert list(reads(_a_raw_read)) and [r for r in reads(_a_raw_read, nested=False) if r[1] == "'error'"]
    for function in (claude_route.classify, claude_route.retries, claude_route._compacting, claude_route._hook,
                     claude_route.stream_fault, claude_route.end_fault, claude_route.mapped_usage):
        raw = [read for read in reads(function) if read[0] not in allowed]
        assert not raw, (function.__name__, raw)
    for function in (claude_route.ClaudeReader.outcome, claude_route.ClaudeJudge.mark):
        raw = [read for read in reads(function, nested=False) if read[1].strip("'\"") in declared]
        assert not raw, (function.__name__, raw)


def _a_raw_read(event):  # the structural test's positive control
    return event.get("error") or event["error"]


def _direct(node):
    """The nodes of ``node`` outside nested functions (a mark's stream callback reads for its own checks)."""
    import ast

    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        return
    yield node
    for child in ast.iter_child_nodes(node):
        yield from _direct(child)


# Bot round 1 (pull request 3713): each case below failed on the head the round reviewed.


def test_every_field_the_route_reads_is_declared_and_an_undeclared_one_is_refused():
    """By construction: every call of ``field`` names a (kind, key) pair the table declares, and the accessor
    refuses an undeclared pair whatever the event, so a read under another kind's key (an assistant's status read
    as ``error_status``) is a mistake that fails here, never a silent nothing."""
    import ast
    import inspect

    with pytest.raises(LookupError):
        claude_route.field({"type": "assistant", "error_status": 429}, "error_status", "assistant")
    assert claude_route.field({"type": "assistant", "api_error_status": 429}, "api_error_status", "assistant") == 429
    assert claude_route.field({"type": "system", "api_error_status": 429}, "api_error_status", "assistant") is None
    calls = [node for node in ast.walk(ast.parse(inspect.getsource(claude_route)))
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "field"]
    assert len(calls) > 30
    for node in calls:
        kind = ast.literal_eval(node.args[2]) if len(node.args) > 2 else "*"
        try:
            keys = [ast.literal_eval(node.args[1])]
        except ValueError:  # a key built from the token names: each of them
            keys = [eval(ast.unparse(node.args[1]), {"key": token}) for token in claude_route.TOKENS]
        for key in keys:
            assert key in {**claude_route.FIELDS["*"], **claude_route.FIELDS[kind]}, ast.unparse(node)


def _events_of_every_kind():
    full = {"subtype": "api_retry", "status": "x", "attempt": 1, "error_status": 429, "error": "rate_limit",
            "api_error_status": 429, "message": {"content": [{"type": "text", "text": "x"}], "stop_reason": "end_turn",
                                                  "usage": {"input_tokens": 1}},
            "rate_limit_info": {"status": "rejected", "resetsAt": 1}, "usage_limit": {"resets_at": 1},
            "is_error": True, "terminal_reason": "api_error", "stop_reason": "end_turn", "result": "x",
            "usage": {"input_tokens": 1}, "structured_output": {"mark": "right"}}
    kinds = (*claude_route.KNOWN_EVENTS, "other")
    return [*({"type": kind} for kind in kinds), *({**full, "type": kind} for kind in kinds), {}, 5, None, []]


def test_every_decision_reads_events_of_every_kind_in_every_role():
    """The accessor's refusal fires only on a mistake of the code, never on what a stream holds: every decision
    function reads events of every kind, an unknown kind, a type-less event and a non-object, before and after the
    model's last output, as the result and with no result, without an error."""
    output = {"type": "assistant", "message": {"content": [{"type": "text", "text": "x"}], "stop_reason": "end_turn"}}
    result = {"type": "result", "subtype": "error_during_execution", "is_error": True}
    for event in _events_of_every_kind():
        for events in ([event], [output, event], [event, output], [output, event, result], [event, result]):
            child = SimpleNamespace(events=events, crashed=None, failed=None, artifact_error=None,
                                    undelivered=False, bad_bytes=0, bad_lines=0)
            claude_route.classify(child), claude_route.stream_fault(child), claude_route.end_fault(child)
            claude_route.retries(child), claude_route.provider_failure(child)
            claude_route.mapped_usage(event if isinstance(event, dict) else None, None)
            claude_route._hook(event if isinstance(event, dict) else {})


@pytest.mark.parametrize("status, want", [(429, "provider"), (400, "session")])
@pytest.mark.parametrize("with_result", [True, False])
def test_an_assistant_error_status_reaches_the_classification(status, want, with_result):
    """An assistant error after the last output carries its status as ``api_error_status``: 429 names the
    provider and 400 the session, with a result and without one (before, the status was read under the system
    retry's key and was lost)."""
    error = {"type": "assistant", "error": "unknown", "api_error_status": status, "message": {"content": []}}
    result = {"type": "result", "subtype": "success", "is_error": True, "terminal_reason": "api_error"} \
        if status == 400 else {"type": "result", "subtype": "error_during_execution", "is_error": True}
    events = [error, result] if with_result else [error]
    kind, details = claude_route.classify(SimpleNamespace(events=events))
    assert (kind, details.get("status")) == (want, status)


def test_a_count_made_as_the_handler_is_installed_is_kept(monkeypatch):
    """An interrupt counted in the instant after the counting handler is installed is not reset to zero."""
    import signal

    real = signal.signal

    def installing(signum, handler):
        previous = real(signum, handler)
        if handler == reader.INTERRUPTS._handler:
            handler(signum, None)  # a SIGINT handled right after the install
        return previous

    monkeypatch.setattr(signal, "signal", installing)
    with reader.INTERRUPTS.installed():
        assert reader.INTERRUPTS.pending()
    reader.INTERRUPTS.count = 0


@pytest.mark.parametrize("window, kind", [(w, k) for w in ("pause", "late") for k in ("reader", "control", "judge")]
                         + [("provider", "reader"), ("provider", "judge")])
def test_a_session_set_up_or_finished_when_a_late_interrupt_comes_is_counted_apart(built, tmp_path, places,
                                                                                    monkeypatch, window, kind):
    """An interrupt in the pause before a session (set up, never launched: no tokens) or after the main thread's
    last look at the count (the session finished, or stopped by its provider: its usage and outcome kept): after a
    continued run, started = counted + abandoned for readers, controls and judgings."""
    import signal
    import threading

    stop = {"mode": "provider_status", "steps": []}
    program = fake(tmp_path, [{"if": prompt.CONTROL, "steps": [{"reply": "2026-01-01"}]},
                              stop if (window, kind) == ("provider", "reader") else {"steps": [{"reply": "row 9"}]}],
                   [stop if (window, kind) == ("provider", "judge") else {"steps": [{"reply": "wrong"}]}])
    route = claude_route.ClaudeReader(login(program, places))
    judge = claude_route.ClaudeJudge(route.account)
    out, sent, main = tmp_path / "run", [], threading.main_thread()
    real_ask, real_pause, real_wait = reader.ask_session, claude_route._Claude.pause, reader._wait_worker
    real_failure = claude_route.provider_failure
    current = {"kind": None}

    def ask_session(route_, shown, *args, **kwargs):
        current["kind"] = "control" if prompt.CONTROL in shown.user else "reader"
        return real_ask(route_, shown, *args, **kwargs)

    def due():
        if not sent and current["kind"] == kind:
            sent.append(True)
            signal.raise_signal(signal.SIGINT)

    def pause(self):
        current["kind"] = "judge" if isinstance(self, claude_route.ClaudeJudge) else current["kind"]
        if window == "pause":
            due()
        return real_pause(self)

    def wait_worker(*args):
        got = real_wait(*args)
        if window != "pause":
            due()  # after the main thread's last look at the count, during the result's conversion
        return got

    def provider_failure(child):
        if window != "pause" and current["kind"] == "judge" and threading.current_thread() is main:
            due()  # the judge's: after its own look at the count
        return real_failure(child)

    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(reader, "ask_session", ask_session)
        m.setattr(claude_route._Claude, "pause", pause)
        m.setattr(reader, "_wait_worker", wait_worker)
        m.setattr(claude_route, "provider_failure", provider_failure)
        chain.chain(built.base / "built", built.path, out, route, judge)
    still_hermetic(tmp_path)
    fake(tmp_path, [{"if": prompt.CONTROL, "steps": [{"reply": "2026-01-01"}]},
                    {"steps": [{"reply": "row 9"}]}], [{"steps": [{"reply": "wrong"}]}])
    record = chain.chain(built.base / "built", built.path, out, route, judge)
    assert sent and record["abandoned"]["sessions"][kind] >= 1
    if window == "pause":
        assert sum(record["abandoned"]["tokens"][kind].values()) == 0
    if window == "provider":  # the stop happened: counted as one, and its session abandoned as one (bot round 2b)
        assert record["abandoned"]["outcomes"].get("provider stop") == 1 and record["provider_stops"][kind] == 1
    for name in chain.KINDS_OF_SESSION:
        assert record["sessions_started"][name] == record["sessions_counted"][name] + \
            record["abandoned"]["sessions"][name], name


def test_an_interrupt_after_the_last_look_while_the_worker_is_not_done_is_the_callers(monkeypatch):
    """The worker has not ended and an interrupt is counted after the wait's last look at the count: the wait
    returns its time-out (the caller then stops as stuck); it never ends the run by the interrupt first."""
    import signal

    class Done:  # never set
        def wait(self, seconds):
            return False

        def is_set(self):
            return False

    class Held(dict):  # the interrupt comes as the wait reads, its last look, whether the worker is done
        def get(self, key, default=None):
            reader.INTERRUPTS._handler(signal.SIGINT, None)
            return super().get(key, default)

    route = SimpleNamespace(cancel=lambda: None, cleanup_grace=0.0)
    with reader.INTERRUPTS.installed():
        assert reader._wait_worker(route, Done(), Held(), reader.POLL, reader.POLL) == (True, None)
        assert reader.INTERRUPTS.pending()
    reader.INTERRUPTS.count = 0


@pytest.mark.parametrize("usage", ["bad", {"input_tokens": "3"}])
def test_a_mistyped_usage_of_a_message_is_unsound_beside_a_provider_status(built, tmp_path, places, usage):
    """A message's usage, or one of its token counts, of a wrong type makes the stream unsound: a failed session
    that keeps its count, never a provider stop with a status of 429."""
    rules = [{"steps": [{"event": {"type": "assistant", "message": {"id": "m", "usage": usage, "content": []}}},
                        {"reply": "", "result": {"is_error": True, "api_error_status": 429}}]}]
    (outcome, reply, _, counts, log), _, _ = session_of(tmp_path, places, built, rules)
    assert outcome == "route error" and counts["sessions"] == 1
    assert "wrong type" in str(log[-1].get("cause"))


def test_a_failure_of_the_gate_beside_a_retry_in_a_session_is_the_gates(built, tmp_path, places):
    """Through a session: the gate fails on a call, and the event on which the route sees its entry is a retry
    with status 429 (evidence: it is in the stream before the harness's stop). The gate's failure decides."""
    retry = {"type": "system", "subtype": "api_retry", "attempt": 1, "error_status": 429, "error": "rate_limit"}
    rules = [{"steps": [{"server_only": "lcm_grep", "arguments": {"query": "row"}},
                        {"event": retry}, {"reply": "", "result": {"is_error": True, "api_error_status": 429}}]}]
    route = claude_route.ClaudeReader(login(fake(tmp_path, rules), places))
    moment = prompt.Moment.from_folder(built.folder)
    tools = reader.Gate("A", moment).definitions
    for name in ("private", "home"):
        fixtures.private_folder(tmp_path / name, exist_ok=True)
    export = tmp_path / "export.jsonl"
    export.write_text("", encoding="utf-8")
    spec = {"root": str(fixtures.REPO), "home": str(tmp_path / "home"), "counter": chain.counter(),
            "private": str(tmp_path / "private"), "folder": str(built.folder), "arm": "A", "cap": reader.CAP,
            "budget": prompt.ANSWERS, "definitions": tools, "export": str(export), "export_sha256": "0" * 64}
    outcome, _, _, counts, log = reader.ask_session(route, fixtures.shown_for(moment, "A", tools), spec,
                                                    seconds=60.0, grace=2.0)  # the gate fails at its first call
    assert any(entry.get("stop") == "gate error" for entry in log), log
    assert (outcome, log[-1].get("cause")) == ("route error", "the gate failed") and counts["sessions"] == 1


def test_a_failure_of_the_gate_is_not_a_provider_stop():
    """Step 0 asks for a sound stream as step 2 (and the README's order) defines it, a failure of the gate
    included: provider evidence beside a gate's failure is the gate's failure."""
    retry = {"type": "system", "subtype": "api_retry", "attempt": 1, "error_status": 429, "error": "rate_limit"}
    child = SimpleNamespace(events=[retry], events_at_stop=None, crashed=None, failed=None, artifact_error=None,
                            undelivered=False, bad_bytes=0, bad_lines=0, timed_out=False, cancelled=False)
    state = {"proof": None, "gate": [{"stop": "gate error", "cause": "RuntimeError"}], "outside": False,
             "bad_id": False, "twice": False, "stop": "gate error"}
    route = claude_route.ClaudeReader.__new__(claude_route.ClaudeReader)
    assert route.outcome(state, child, None, False, 0) == ("route error", None, "the gate failed")


@pytest.mark.parametrize("option, value", [("--spacing", "nan"), ("--spacing", "inf"), ("--spacing", "-1"),
                                           ("--step-seconds", "nan"), ("--step-seconds", "inf"),
                                           ("--step-seconds", "0"), ("--window", "0"), ("--reserve", "-1")])
def test_a_number_of_the_command_that_cannot_work_is_refused_before_anything_starts(built, tmp_path, monkeypatch,
                                                                                   capsys, option, value):
    """Every number of the chain command is refused at the start, before a set-up check starts a child or the run
    binds anything: a spacing or a time limit that is not a finite number, or a token count that cannot hold."""
    started = []
    monkeypatch.setattr(claude_route.Account, "check", lambda *a, **k: started.append(True) or pytest.fail("checked"))
    code = run.main(["chain", "--built", str(built.base / "built"), "--cases", str(built.path), "--out",
                     str(tmp_path / "run"), "--reader", "claude-p", "--judge", "claude-p", option, value])
    assert code == 2 and not started and not (tmp_path / "run").exists()
    assert "memory experiment failed" in capsys.readouterr().err


def test_a_set_up_check_whose_group_is_not_proven_gone_is_stuck(tmp_path, places, monkeypatch):
    """An interrupt during a set-up check whose process group cannot be proven gone stops as stuck, never as an
    interrupt."""
    import signal
    import threading
    import time

    program, ready = tmp_path / "slow-claude", tmp_path / "ready"
    program.write_text(f"#!/bin/sh\ntouch {shlex.quote(str(ready))}\nexec sleep 30\n", encoding="utf-8")
    program.chmod(0o755)
    monkeypatch.setattr(claude_route.Child, "group_gone", lambda self, until: False)
    def when_ready():  # counted through the handler, only once the check runs: no real signal, none late
        for _ in range(400):
            if ready.exists():
                reader.INTERRUPTS._handler(signal.SIGINT, None)
                return
            time.sleep(0.025)

    sender = threading.Thread(target=when_ready, daemon=True)
    with pytest.raises(claude_route.Stuck):
        with reader.INTERRUPTS.installed():
            sender.start()
            claude_route.Account.check(str(program), home=places.home, temp=places.temp)
    sender.join(15)
    reader.INTERRUPTS.count = 0


# Bot round 1, the re-read (four named changes): each case below failed at 615a5deb9.


@pytest.mark.parametrize("way", ["ended", "interrupted", "timeout"])
def test_a_set_up_checks_group_is_proven_gone_on_every_way_out(tmp_path, monkeypatch, way):
    """A set-up check with a descendant that outlives it: whether its leader ends by itself, an interrupt is counted
    while it runs, or its time limit comes, its whole group is gone when the check ends; and the group is signalled
    only while the leader is not reaped (its id surely the check's own): after the reap, only probes (signal 0).
    No real signal is sent: the interrupt is counted through the handler, as a real one would be."""
    import os
    import signal
    import subprocess
    import threading
    import time

    ready, leader, descendant = tmp_path / "ready", tmp_path / "leader", tmp_path / "descendant"
    program = tmp_path / "check"
    leader_q, descendant_q, ready_q = (shlex.quote(str(path)) for path in (leader, descendant, ready))
    program.write_text(f"#!/bin/sh\necho $$ > {leader_q}\nsleep 30 >/dev/null 2>&1 &\necho $! > {descendant_q}\n"
                       f"touch {ready_q}\necho done\n" + ("" if way == "ended" else "exec sleep 30\n"), encoding="utf-8")
    program.chmod(0o755)
    events, real_killpg, real_waitpid = [], os.killpg, os.waitpid

    def killpg(group, sig):
        events.append(("signal", group, sig))
        return real_killpg(group, sig)

    def waitpid(pid, options):
        got = real_waitpid(pid, options)
        if got[0]:
            events.append(("reaped", got[0], 0))
        return got

    def interrupt():
        for _ in range(400):
            if ready.exists():
                reader.INTERRUPTS._handler(signal.SIGINT, None)
                return
            time.sleep(0.025)

    sender, caught, output = threading.Thread(target=interrupt, daemon=True), None, None
    with monkeypatch.context() as m, reader.INTERRUPTS.installed():
        m.setattr(os, "killpg", killpg)
        m.setattr(os, "waitpid", waitpid)
        if way == "interrupted":
            sender.start()
        try:
            output = claude_route._polled([str(program)], {"PATH": "/usr/bin:/bin"}, str(tmp_path),
                                          seconds=1.0 if way == "timeout" else 60)
        except BaseException as error:  # noqa: BLE001 - the interrupt's end or the time limit, looked at below
            caught = error
    if sender.ident is not None:
        sender.join(15)
    reader.INTERRUPTS.count = 0
    still_hermetic(tmp_path)
    assert type(caught) is {"ended": type(None), "interrupted": KeyboardInterrupt,
                            "timeout": subprocess.TimeoutExpired}[way], repr(caught)
    assert way != "ended" or output == "done\n"
    ours = [event for event in events if event[1] == int(leader.read_text())]
    reaped = next(i for i, event in enumerate(ours) if event[0] == "reaped")
    assert ("signal", ours[0][1], signal.SIGKILL) in ours[:reaped], ours
    assert all(event[2] == 0 for event in ours[reaped:]), ours  # after the reap: probes only
    pid = int(descendant.read_text())
    for _ in range(250):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.02)
    else:
        os.kill(pid, 9)
        pytest.fail("the set-up check's descendant outlived it")


def test_a_set_up_check_that_never_stops_writing_ends_at_its_limit(tmp_path):
    """A set-up check that writes without end (its output never closes) still ends at its limit: each slice of the
    wait counts, a read included; its group is gone when it ends."""
    import os
    import subprocess
    import time

    descendant = tmp_path / "descendant"
    program = tmp_path / "check"
    program.write_text(f"#!/bin/sh\nsleep 30 >/dev/null 2>&1 &\necho $! > {shlex.quote(str(descendant))}\n"
                       "while :; do echo x; done\n",
                       encoding="utf-8")
    program.chmod(0o755)
    begun = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        claude_route._polled([str(program)], {"PATH": "/usr/bin:/bin"}, str(tmp_path), seconds=0.5)
    assert time.monotonic() - begun < 10
    pid = int(descendant.read_text())
    for _ in range(250):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.02)
    else:
        os.kill(pid, 9)
        pytest.fail("the set-up check's descendant outlived it")


def test_each_launch_is_a_new_group_of_its_own(tmp_path):
    """Both launches (a set-up check, a session's child) start a new session as the launch returns: the group id is
    the child's own pid, never 0 and never the caller's group."""
    import os
    import sys

    probe = "import os, time; print(os.getpid(), os.getpgid(0), os.getsid(0), flush=True); time.sleep(0.5)"
    pid, group, session = map(int, claude_route._polled([sys.executable, "-c", probe], {"PATH": "/usr/bin:/bin"},
                                                        str(tmp_path)).split())
    assert pid == group == session and group not in (0, os.getpgid(0))
    child = claude_route.Child([sys.executable, "-c", probe], {"PATH": "/usr/bin:/bin"}, str(tmp_path))
    try:
        assert os.getpgid(child.proc.pid) == child.proc.pid != os.getpgid(0)  # at once, before anything is read
        pid, group, session = map(int, child.proc.communicate(timeout=30)[0].split())
        assert pid == group == session == child.proc.pid
    finally:
        child.proc.kill()
        child.proc.wait()


def test_a_worker_stuck_as_the_interrupt_comes_stays_stuck():
    """The worker reports ``Stuck`` and ends just as an interrupt is counted after the wait's last look: its
    ``Stuck`` goes first; the run never ends by the interrupt with the group unproven."""
    import signal

    box = {}

    class Done:
        calls = 0

        def wait(self, seconds):
            return False

        def is_set(self):
            Done.calls += 1
            if Done.calls == 2:  # the worker's last moment: its whole outcome (``Stuck``), then done; the interrupt
                box["out"] = {"stuck": reader.Stuck("group unproven")}
                reader.INTERRUPTS._handler(signal.SIGINT, None)
                return True
            return False

    route = SimpleNamespace(cancel=lambda: None, cleanup_grace=0.0)
    with reader.INTERRUPTS.installed():
        with pytest.raises(BaseException) as caught:  # before: a KeyboardInterrupt, which would end the test run
            reader._wait_worker(route, Done(), box, reader.POLL, reader.POLL)
    reader.INTERRUPTS.count = 0
    assert isinstance(caught.value, reader.Stuck), repr(caught.value)


@pytest.mark.parametrize("interrupt", [True, False])
@pytest.mark.parametrize("call", ["step", "session"])
@pytest.mark.parametrize("look", range(1, 13))
def test_a_worker_stuck_wherever_it_ends_among_the_callers_looks_stays_stuck(monkeypatch, call, look, interrupt):
    """The worker ends with ``Stuck`` and an interrupt is counted at the same moment, at any of the caller's looks
    at whether it is done (the reviewer's: the caller's own check after the wait; the earlier: the wait's last
    look): its ``Stuck`` reaches the caller, never the interrupt's end."""
    import signal

    worker = []

    class Done:
        calls, finished = 0, False

        def wait(self, seconds):
            return self.look()

        def is_set(self):
            return self.look()

        def look(self):
            Done.calls += 1
            if Done.calls == look:
                worker[0]()
                if interrupt:  # without one: the worker done just after the wait gave up (bot round 2)
                    reader.INTERRUPTS._handler(signal.SIGINT, None)
            return self.finished

        def set(self):
            self.finished = True

    class Thread:
        def __init__(self, *, target, daemon):
            worker.append(target)

        def start(self):
            pass

    def stuck(*args):
        raise reader.Stuck("group unproven")

    route = SimpleNamespace(cancel=lambda: None, cleanup_grace=0.0, step=stuck, session=stuck)
    monkeypatch.setattr(reader, "threading", SimpleNamespace(Event=Done, Thread=Thread,
                                                             main_thread=reader.threading.main_thread,
                                                             current_thread=reader.threading.current_thread))
    with reader.INTERRUPTS.installed():
        with pytest.raises(BaseException) as caught:  # before: a KeyboardInterrupt, which would end the test run
            if call == "step":
                reader._bounded(route, None, None, [], reader.POLL, reader.POLL)
            else:
                reader.ask_session(route, None, {"definitions": []}, seconds=reader.POLL, grace=reader.POLL)
    reader.INTERRUPTS.count = 0
    assert isinstance(caught.value, reader.Stuck), repr(caught.value)


def test_a_set_up_check_is_timed_by_its_waits_not_by_its_reads(tmp_path):
    """Many short flushed lines inside the limit are read whole (before, each read spent a slice of the limit and
    the check timed out early); a silent check still times out at its limit."""
    import subprocess
    import sys
    import time

    program = "import time\nfor i in range(160):\n    print(i, flush=True)\n    time.sleep(0.01)\n"
    output = claude_route._polled([sys.executable, "-c", program], {"PATH": "/usr/bin:/bin"}, str(tmp_path),
                                  seconds=6)
    assert output.split() == [str(i) for i in range(160)]
    begun = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        claude_route._polled(["/bin/sleep", "30"], {"PATH": "/usr/bin:/bin"}, str(tmp_path), seconds=0.5)
    assert 0.4 < time.monotonic() - begun < 10


def test_a_set_up_checks_cleanup_has_no_wait_without_a_bound(tmp_path, monkeypatch):
    """A reap that does not come within its bound ends as stuck; no wait without a bound follows (before, the
    ``Popen`` block's exit waited without one)."""
    import subprocess
    import sys

    waits, real_popen = [], subprocess.Popen

    class Popen(real_popen):
        def wait(self, timeout=None):
            waits.append(timeout)
            got = super().wait(timeout=timeout)  # reaped for real; then told as if it had not come
            if timeout is not None:
                raise subprocess.TimeoutExpired(self.args, timeout)
            return got

    monkeypatch.setattr(subprocess, "Popen", Popen)
    with pytest.raises(claude_route.Stuck):
        claude_route._polled([sys.executable, "-c", "print('done')"], {"PATH": "/usr/bin:/bin"}, str(tmp_path))
    assert waits and None not in waits, waits


@pytest.mark.parametrize("with_result", [False, True])
def test_the_last_output_decides_first_with_or_without_a_result(with_result):
    """An assistant error that carries a provider's status and word and a refusal of its own: the session's
    failure, with a result and without one (before, without a result it was the provider's)."""
    error = {"type": "assistant", "error": "rate_limit", "api_error_status": 429,
             "message": {"content": [], "stop_reason": "refusal"}}
    result = {"type": "result", "subtype": "error_during_execution", "is_error": True}
    events = [error, result] if with_result else [error]
    assert claude_route.classify(SimpleNamespace(events=events))[0] == "session"


def test_sessions_whose_gate_failed_start_no_unknown_streak(built, tmp_path, places):
    """Three sessions in a row whose gate failed, each with an error result that names nothing: failed sessions,
    never a provider's stop with the word "unknown"."""
    rules = [{"steps": [{"server_only": "lcm_grep", "arguments": {"query": "row"}},
                        {"event": {"type": "result", "subtype": "success", "is_error": True}}]}]
    route = claude_route.ClaudeReader(login(fake(tmp_path, rules), places))
    moment = prompt.Moment.from_folder(built.folder)
    tools = reader.Gate("A", moment).definitions
    for name in ("private", "home"):
        fixtures.private_folder(tmp_path / name, exist_ok=True)
    export = tmp_path / "export.jsonl"
    export.write_text("", encoding="utf-8")
    spec = {"root": str(fixtures.REPO), "home": str(tmp_path / "home"), "counter": chain.counter(),
            "private": str(tmp_path / "private"), "folder": str(built.folder), "arm": "A", "cap": reader.CAP,
            "budget": prompt.ANSWERS, "definitions": tools, "export": str(export), "export_sha256": "0" * 64}
    for _ in range(claude_route.UNKNOWN_IN_A_ROW):
        outcome, _, _, _, log = reader.ask_session(route, fixtures.shown_for(moment, "A", tools), spec,
                                                   seconds=60.0, grace=2.0)  # the gate fails at its first call
        assert (outcome, log[-1].get("cause")) == ("route error", "the gate failed")
        assert route.account.unknown_in_a_row == 0


# Bot round 2 (562449eaf): each case below failed at f1cff09b5.

@pytest.mark.parametrize("status", [429, float("inf")])
def test_a_status_that_is_not_a_finite_number_is_unsound_before_any_stop(status):
    """A status of 1e309 reads as infinity: of a wrong kind, the stream is unsound (step 2) before a provider stop is
    accepted; a finite 429 still stops the run."""
    events = [{"type": "system", "subtype": "api_retry", "attempt": 1, "error_status": 429, "error": "rate_limit"},
              {"type": "result", "subtype": "success", "is_error": True, "api_error_status": status}]
    child = SimpleNamespace(events=events, timed_out=False, cancelled=False, crashed=None, failed=None,
                            artifact_error=False, undelivered=False, bad_lines=0, bad_bytes=0)
    got = claude_route.ClaudeReader.outcome(None, {"proof": None, "gate": []}, child, events[-1], False, 0)
    if status == 429:
        assert got[0] == "provider stop"
    else:
        assert got[:2] == ("route error", None) and got[2] == "an event has a field of the wrong type", got


@pytest.mark.parametrize("flag", [True, False, "absent", None, "false", 0])
def test_a_tool_results_flag_of_a_wrong_kind_is_unsound_before_any_stop(flag):
    """A tool result's ``is_error`` that is present and not a boolean (an explicit null too) makes the stream unsound
    (step 2), before a provider stop is accepted; a missing flag and a real boolean are sound."""
    block = {"type": "tool_result", "tool_use_id": "use1", "content": "x",
             **({} if flag == "absent" else {"is_error": flag})}
    events = [{"type": "user", "message": {"content": [block]}},
              {"type": "system", "subtype": "api_retry", "attempt": 1, "error_status": 429, "error": "rate_limit"},
              {"type": "result", "subtype": "success", "is_error": True, "api_error_status": 429}]
    child = SimpleNamespace(events=events, timed_out=False, cancelled=False, crashed=None, failed=None,
                            artifact_error=False, undelivered=False, bad_lines=0, bad_bytes=0)
    got = claude_route.ClaudeReader.outcome(None, {"proof": None, "gate": []}, child, events[-1], False, 0)
    assert got[0] == ("provider stop" if type(flag) is bool or flag == "absent" else "route error"), got


def test_a_saved_stops_status_that_is_not_finite_is_left_out_of_the_record(built, tmp_path, places):
    """A saved audit whose stop holds a status that is not a finite number (an older run's) does not block the
    public record: that status is left out, the rest kept."""
    rules = [{"if": prompt.CONTROL, "steps": [{"reply": "2026-01-01"}]}, {"steps": [{"reply": "row 9"}]}]
    route = claude_route.ClaudeReader(login(fake(tmp_path, rules), places))
    out = tmp_path / "run"
    chain.chain(built.base / "built", built.path, out, route, marks.ScriptedJudge())
    audit = chain.load(out / chain.PRIVATE / "audit.json", {})
    audit["last_provider_stop"] = {"status": float("inf"), "error": "rate_limit"}
    (out / chain.PRIVATE / "audit.json").write_text(json.dumps(audit), encoding="utf-8")
    record = chain.chain(built.base / "built", built.path, out, route, marks.ScriptedJudge())
    assert record["last_provider_stop"] == {"error": "rate_limit"}


@pytest.mark.parametrize("cut", ["pause", "provider"])
def test_a_repeated_judging_is_counted_once_it_launched(built, tmp_path, places, monkeypatch, cut):
    """A failed judging done again is counted as repeated once it launched: an interrupt in its pause (set up, never
    launched) counts no repeat, so the continuation that does it counts one; one that launched and was stopped by
    its provider is counted, and so is the continuation's."""
    import signal

    program = fake(tmp_path, [{"steps": [{"reply": "row 9"}]}], [{"steps": [{"reply": "invalid"}]}])
    route = claude_route.ClaudeReader(login(program, places))
    judge = claude_route.ClaudeJudge(route.account)
    out = tmp_path / "run"
    first = chain.chain(built.base / "built", built.path, out, route, judge)
    failures = sum(e.get("outcome") == "judge error" for c in first["cases"] for e in c["arms"].values())
    assert failures
    fake(tmp_path, [{"steps": [{"reply": "must not run"}]}],
         [{"mode": "provider_status", "steps": []} if cut == "provider" else {"steps": [{"reply": "wrong"}]}])
    sent, real_pause = [], claude_route._Claude.pause

    def pause(self):
        if cut == "provider":
            sent.append(True)
        elif isinstance(self, claude_route.ClaudeJudge) and not sent:
            sent.append(True)
            reader.INTERRUPTS._handler(signal.SIGINT, None)  # counted in the pause: the judging never launches
        return real_pause(self)

    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt if cut == "pause" else reader.ProviderStop):
        m.setattr(claude_route._Claude, "pause", pause)
        chain.chain(built.base / "built", built.path, out, route, judge)
    still_hermetic(tmp_path)
    reader.INTERRUPTS.count = 0
    fake(tmp_path, [{"steps": [{"reply": "must not run"}]}], [{"steps": [{"reply": "wrong"}]}])
    third = chain.chain(built.base / "built", built.path, out, route, judge)
    assert sent and third["judgings_repeated"] == failures + (cut == "provider"), (third["judgings_repeated"], failures)


@pytest.mark.parametrize("kind", ["reader", "control", "judge"])
def test_a_session_that_fails_after_its_launch_keeps_the_records_balance(built, tmp_path, places, monkeypatch, kind):
    """Through ``chain``: sessions set up are those counted and those abandoned, for every kind, when the stream's
    start fails after the launch."""
    rules = [{"if": prompt.CONTROL, "steps": [{"reply": "2026-01-01"}]}, {"steps": [{"reply": "row 9"}]}]
    route = claude_route.ClaudeReader(login(fake(tmp_path, rules, [{"steps": [{"reply": "wrong"}]}]), places))
    judge = claude_route.ClaudeJudge(route.account)
    real_start = claude_route.Child.start

    def start(self, stdin_text, on_event):
        judging, control = "--json-schema" in self.proc.args, prompt.CONTROL in stdin_text
        if {"judge": judging, "control": control and not judging, "reader": not (control or judging)}[kind]:
            raise RuntimeError("can't start new thread")
        return real_start(self, stdin_text, on_event)

    monkeypatch.setattr(claude_route.Child, "start", start)
    record = chain.chain(built.base / "built", built.path, tmp_path / "run", route, judge)
    abandoned = (record.get("abandoned") or {}).get("sessions", {})
    assert record["sessions_started"][kind] > 0
    for name, started in record["sessions_started"].items():
        assert started == record["sessions_counted"][name] + abandoned.get(name, 0), (name, record["sessions_counted"])


@pytest.mark.parametrize("kind", ["reader", "judge"])
def test_a_session_that_fails_after_its_launch_is_counted(built, tmp_path, places, monkeypatch, kind):
    """The child launched and its stream's start failed: the session ran (counted, its tokens unknown), after its
    group was proven gone; a launch that fails counts none."""
    def start(self, stdin_text, on_event):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(claude_route.Child, "start", start)
    if kind == "reader":
        (outcome, _, _, counts, _), _, _ = session_of(tmp_path, places, built, [{"steps": [{"reply": "x"}]}])
        assert outcome == "route error" and counts["sessions"] == 1 and counts["usage_unknown"] == 1, counts
    else:
        judge = claude_route.ClaudeJudge(login(fake(tmp_path, judge_rules=[{"steps": [{"reply": "x"}]}]), places))
        with pytest.raises(claude_route.RouteError):
            judge.mark({"question": "q", "expected": "e", "stale": "", "reply": "r", "marks": list(marks.MARKS)})
        assert judge.last and judge.last["usage"]["sessions"] == 1 and judge.last["usage"]["usage_unknown"] == 1


def test_an_event_lands_wholly_before_or_after_the_stops_cut(monkeypatch):
    """The stop's time and its cut of the events are taken in one step: an event the reader appends while the stop
    takes them comes after the cut, never inside it."""
    import threading
    import time as real_time

    cue, line = threading.Event(), b'{"type": "system", "subtype": "status"}\n'

    def lines():
        cue.wait(5)
        yield line

    proc = SimpleNamespace(pid=987654, stdin=SimpleNamespace(write=lambda data: None, close=lambda: None),
                           stdout=lines(), stderr=iter(()))
    monkeypatch.setattr(claude_route.subprocess, "Popen", lambda *a, **k: proc)
    monkeypatch.setattr(claude_route.Child, "_stop", lambda self: None)
    child = claude_route.Child([], {}, ".")

    def monotonic():  # inside the stop's sample: the reader gets its line and is given time to append it
        if child.stop_lock.locked() and not cue.is_set():
            cue.set()
            for _ in range(30):
                if child.events:
                    break
                real_time.sleep(0.01)
        return real_time.monotonic()

    monkeypatch.setattr(claude_route, "time", SimpleNamespace(monotonic=monotonic, sleep=real_time.sleep))
    child.start("", lambda event, owner: None)
    child.stop()
    for _ in range(300):
        if child.events:
            break
        real_time.sleep(0.01)
    assert len(child.events) == 1 and child.events_at_stop == 0, (len(child.events), child.events_at_stop)


def test_an_interrupt_counted_as_a_provider_stop_leaves_is_looked_at(tmp_path, monkeypatch):
    """A direct call whose route stops for its provider: an interrupt counted while the handler is still in (as it
    is put back) ends the call as the interrupt, keeping the stop's usage; never the provider stop."""
    import signal

    real_signal = signal.signal

    def restoring(signum, handler):  # an interrupt already due runs as the handler is put back: counted
        if signum == signal.SIGINT and handler != reader.INTERRUPTS._handler:
            reader.INTERRUPTS._handler(signal.SIGINT, None)
        return real_signal(signum, handler)

    def session(*args):
        stop = reader.ProviderStop({"status": 429})
        stop.usage = {"input_tokens": 5}
        raise stop

    route = SimpleNamespace(cancel=lambda: None, cleanup_grace=0.0, session=session)
    with monkeypatch.context() as m, pytest.raises(BaseException) as caught:
        m.setattr(signal, "signal", restoring)
        reader.ask_session(route, None, {"definitions": []}, seconds=1.0, grace=reader.POLL)
    still_hermetic(tmp_path)
    reader.INTERRUPTS.count = 0
    assert isinstance(caught.value, KeyboardInterrupt), repr(caught.value)
    assert caught.value.outcome == "provider stop" and caught.value.usage == {"input_tokens": 5}


def test_an_interrupt_counted_on_a_stops_way_out_exits_as_the_interrupt(built, tmp_path, monkeypatch, capsys):
    """The command: a provider stop with an interrupt counted on its way out exits 130 with its one line, never 75."""
    import signal

    home = tmp_path / "home"
    fixtures.private_folder(home)

    def chained(*args, **kwargs):  # the whole ``chain``: the stop has left the run when the interrupt is counted
        reader.INTERRUPTS._handler(signal.SIGINT, None)
        stop = reader.ProviderStop({"status": 429})
        stop.kind = "reader"
        raise stop

    monkeypatch.setattr(claude_route.Account, "check", lambda program, **kw: SimpleNamespace(
        claude=program, home=kw["home"], temp=kw["temp"], ended_at=None, version="fake", identity="invented"))
    monkeypatch.setattr(chain, "chain", chained)
    code = run.main(["chain", "--built", str(built.base / "built"), "--cases", str(built.path), "--out",
                     str(tmp_path / "out"), "--reader", "claude-p", "--judge", "claude-p", "--claude",
                     str(tmp_path / "fake-only"), "--claude-home", str(tmp_path / "h"), "--claude-temp", str(tmp_path)])
    err = capsys.readouterr().err
    assert code == 130 and len(err.splitlines()) == 1 and "interrupted" in err, (code, err.count("\n"))


def test_a_set_up_checks_output_is_taken_once_its_leader_has_exited(tmp_path):
    """A check that writes its output, closes it and keeps running has not finished: it times out at its limit
    (as ``communicate`` did), and its group is gone; a check that ends is read whole."""
    import subprocess
    import sys
    import time

    assert claude_route._polled([sys.executable, "-c", "print('done')"], {"PATH": "/usr/bin:/bin"},
                                str(tmp_path)) == "done\n"
    begun = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        claude_route._polled(["/bin/sh", "-c", "echo done; exec 1>&-; exec sleep 30"], {"PATH": "/usr/bin:/bin"},
                             str(tmp_path), seconds=0.5)
    assert time.monotonic() - begun < 10


# Bot round 2b (cfb401c7f): each case below failed at cfb401c7f.

@pytest.mark.parametrize("when", ["before", "during"])
def test_a_set_up_checks_leader_that_has_already_exited_is_an_exit(tmp_path, monkeypatch, when):
    """The leader exits (a zombie, not reaped) before the watch on its exit is registered, or while it is: that is
    its exit, never a failed check; the watch is closed on every way out."""
    import select
    import subprocess
    import sys
    import time

    real_popen, opened, closed = subprocess.Popen, [], []

    def popen(*args, **kwargs):  # the check has printed and exited before the watch is registered
        proc = real_popen(*args, **kwargs)
        if when == "before":
            time.sleep(0.3)
        return proc

    monkeypatch.setattr(subprocess, "Popen", popen)
    if hasattr(select, "kqueue") and not hasattr(claude_route.os, "pidfd_open"):
        real_kqueue = select.kqueue

        class Queue:  # the real queue; its registration waits until the leader has exited
            def __init__(self):
                self.queue = real_kqueue()
                opened.append(self)

            def control(self, changes, *rest):
                if when == "during":
                    time.sleep(0.3)
                return self.queue.control(changes, *rest)

            def fileno(self):
                return self.queue.fileno()

            def close(self):
                closed.append(self)
                self.queue.close()

        monkeypatch.setattr(select, "kqueue", Queue)
    assert claude_route._polled([sys.executable, "-c", "print('done')"], {"PATH": "/usr/bin:/bin"},
                                str(tmp_path)) == "done\n"
    assert len(closed) == len(opened)


@pytest.mark.parametrize("waitid", [True, False])
def test_a_set_up_check_with_neither_a_pidfd_nor_a_kqueue(tmp_path, monkeypatch, waitid):
    """Neither facility: the exit is learned without reaping where ``waitid`` with ``WNOWAIT`` exists, else the check
    is refused with a clear sentence (never an ``AttributeError``); the check's group is gone either way."""
    import os
    import select
    import sys

    monkeypatch.delattr(os, "pidfd_open", raising=False)
    monkeypatch.delattr(select, "kqueue", raising=False)
    if not waitid:
        monkeypatch.delattr(os, "waitid", raising=False)
    leader = tmp_path / "leader"
    program = "import os, sys; open(sys.argv[1], 'w').write(str(os.getpid())); print('done')"
    if waitid and hasattr(os, "waitid"):
        assert claude_route._polled([sys.executable, "-c", program, str(leader)], {"PATH": "/usr/bin:/bin"},
                                    str(tmp_path)) == "done\n"
    else:
        with pytest.raises(claude_route.RehearsalError, match="no way to see a set-up check's end"):
            claude_route._polled([sys.executable, "-c", program, str(leader)], {"PATH": "/usr/bin:/bin"},
                                 str(tmp_path))
    if leader.exists():
        with pytest.raises(ProcessLookupError):
            os.killpg(int(leader.read_text()), 0)


def test_a_set_up_check_never_returns_its_output_after_its_limit(tmp_path, monkeypatch):
    """Each wait is capped by the time left and the limit is looked at before the output is taken: with a clock that
    moves by each wait's whole cap, the check returns within its limit or times out, never after it."""
    import select
    import subprocess
    import sys
    import time as real_time

    clock, real_select = [0.0], select.select

    def waited(read, write, error, timeout):
        if not clock[0]:
            real_time.sleep(0.3)  # its output and its exit are there at the first wait
        got = real_select(read, write, error, timeout)
        clock[0] += timeout  # as if each wait took its whole cap
        return got

    monkeypatch.setattr(select, "select", waited)
    monkeypatch.setattr(claude_route, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=real_time.sleep))
    try:
        claude_route._polled([sys.executable, "-c", "print('done')"], {"PATH": "/usr/bin:/bin"}, str(tmp_path),
                             seconds=0.07)
    except subprocess.TimeoutExpired:
        pass
    assert clock[0] <= 0.07 + 1e-9, clock[0]  # returned or timed out, never after the limit


def test_a_repeated_judging_whose_launches_fail_counts_no_repeat(built, tmp_path, places, monkeypatch):
    """Failed judgings done again whose launches all fail (no process started) count no repeat: a repeat is counted
    only once it launched."""
    program = fake(tmp_path, [{"steps": [{"reply": "row 9"}]}], [{"steps": [{"reply": "invalid"}]}])
    route = claude_route.ClaudeReader(login(program, places))
    judge = claude_route.ClaudeJudge(route.account)
    out = tmp_path / "run"
    first = chain.chain(built.base / "built", built.path, out, route, judge)
    assert sum(e.get("outcome") == "judge error" for c in first["cases"] for e in c["arms"].values())

    def launch(self, command, env, cwd):
        raise OSError("the launch failed")

    monkeypatch.setattr(claude_route.Child, "__init__", launch)
    second = chain.chain(built.base / "built", built.path, out, route, judge)
    assert second["judgings_repeated"] == 0, second["judgings_repeated"]


def test_an_interrupt_counted_as_the_stops_line_is_made_exits_as_the_interrupt(built, tmp_path, monkeypatch, capsys):
    """The command: an interrupt counted while the provider stop's line is made exits 130 with its one line."""
    import signal

    fixtures.private_folder(tmp_path / "home")

    class Stop(reader.ProviderStop):
        def __str__(self):
            reader.INTERRUPTS._handler(signal.SIGINT, None)
            return "provider refused or failed a request"

    def chained(*args, **kwargs):
        stop = Stop({"status": 429})
        stop.kind = "reader"
        raise stop

    monkeypatch.setattr(claude_route.Account, "check", lambda program, **kw: SimpleNamespace(
        claude=program, home=kw["home"], temp=kw["temp"], ended_at=None, version="fake", identity="invented"))
    monkeypatch.setattr(chain, "chain", chained)
    code = run.main(["chain", "--built", str(built.base / "built"), "--cases", str(built.path), "--out",
                     str(tmp_path / "out"), "--reader", "claude-p", "--judge", "claude-p", "--claude",
                     str(tmp_path / "fake-only"), "--claude-home", str(tmp_path / "h"), "--claude-temp", str(tmp_path)])
    err = capsys.readouterr().err
    assert code == 130 and len(err.splitlines()) == 1 and "interrupted" in err, (code, err.count("\n"))


def test_a_provider_stop_leaving_its_worker_as_an_interrupt_comes_is_counted_once(built, tmp_path, places,
                                                                                 monkeypatch):
    """An interrupt counted in the worker while its provider stop is decided: the stop happened, so it is counted
    under ``provider_stops`` as one, with its details, and its session is abandoned as one: the record says one
    thing."""
    import signal
    import threading

    rules = [{"if": prompt.CONTROL, "steps": [{"reply": "2026-01-01"}]}, {"mode": "provider_status", "steps": []}]
    route = claude_route.ClaudeReader(login(fake(tmp_path, rules), places))
    sent, real_failure = [], claude_route.provider_failure

    def provider_failure(child):
        if threading.current_thread() is not threading.main_thread() and not sent:
            sent.append(True)
            reader.INTERRUPTS._handler(signal.SIGINT, None)
        return real_failure(child)

    out = tmp_path / "run"
    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(claude_route, "provider_failure", provider_failure)
        chain.chain(built.base / "built", built.path, out, route, marks.ScriptedJudge())
    still_hermetic(tmp_path)
    reader.INTERRUPTS.count = 0
    rules[1].pop("mode")
    rules[1]["steps"] = [{"reply": "row 9"}]
    fake(tmp_path, rules)
    record = chain.chain(built.base / "built", built.path, out, route, marks.ScriptedJudge())
    assert sent and record["abandoned"]["outcomes"].get("provider stop") == 1
    assert record["provider_stops"]["reader"] == 1 and record["last_provider_stop"] == {"status": 429}


# The follow-up before a run on real text: seven points of a whole-range read and two listed rows.

# Point E: a fresh process, whose temp folder (TMPDIR and SQLITE_TMPDIR) is the watched one from its first
# instruction, so it is the folder SQLite really uses whatever its version (some read both once, as ``import
# sqlite3`` initialises the library); a file made there is seen by the folder's time and, for a file that never
# gets a name there (Linux's O_TMPFILE), by the process's open files. The control turns off the protection of the
# connections that are not the tool's own (the product's).
WATCH = """
import fcntl, json, os, sys, threading, time
watched, out, mode = sys.argv[1], sys.argv[2], sys.argv[3]
seen, done = set(), threading.Event()
fds = "/proc/self/fd" if os.path.isdir("/proc/self/fd") else "/dev/fd"

def look():
    while not done.is_set():
        for n in map(int, os.listdir(fds)):
            try:
                path = os.readlink(f"/proc/self/fd/{n}") if os.path.isdir("/proc/self/fd") else \\
                    fcntl.fcntl(n, 50, bytes(1024)).split(b"\\0")[0].decode()
            except (OSError, ValueError):
                continue
            if path.startswith(watched + os.sep):
                seen.add(n)
        time.sleep(0.002)

threading.Thread(target=look, daemon=True).start()
from bench.instruments.memory_experiment import asof, run
if mode == "product":  # the control: only the tool's own connections protected
    asof.temp_in_memory = run.temp_in_memory = lambda: (lambda: None)

def touched(step):  # [a file was made in the watched folder, what the step returned]
    seen.clear()
    before = os.stat(watched).st_mtime_ns
    code = step()
    time.sleep(0.05)
    return [bool(seen) or os.stat(watched).st_mtime_ns != before or bool(os.listdir(watched)), code]
"""

MAIN = WATCH + """
stages = json.loads(sys.argv[4])
found = {name: touched(lambda: run.main(argv)) for name, argv in stages.items()}
from hermes_lcm import diagnostics
found["the product's own name for connect is the protected one"] = diagnostics.connect is not __import__("sqlite3").connect
done.set()
open(out, "w").write(json.dumps(found))
"""

GATE = WATCH + """
import io
from bench.instruments.memory_experiment import gate_server
sys.stdout = protocol = io.StringIO()  # the gate's answers, read back below
found = touched(lambda: gate_server.main([sys.argv[4]]))
answers = [json.loads(line) for line in protocol.getvalue().splitlines() if line.strip()]
found.append(len(answers) == int(sys.argv[5]) and all(
    "error" not in a and not a.get("result", {}).get("isError") for a in answers))  # every call answered, no error
done.set()
open(out, "w").write(json.dumps(found))
"""


def spilling_store(tmp_path):
    """A generated store large enough to spill (about 4 MB of generated text), one case, its scripted reader."""
    import sqlite3
    from contextlib import closing

    from bench.instruments.memory_experiment import fixture

    source, home = tmp_path / "store.sqlite3", tmp_path / "source-home"
    home.mkdir(mode=0o700)
    turn = fixture.continued(source, home)["turns"]["turn"]
    with closing(sqlite3.connect(source)) as db, db:
        db.execute("UPDATE messages SET content = ? WHERE store_id < ?", ("GENERATED_SPILL_MARKER beans " * 15_000,
                                                                          turn))
    cases, rules = tmp_path / "cases.jsonl", tmp_path / "rules.json"
    cases.write_text(json.dumps({"turn": turn, "question": fixtures.QUESTION, "expected": "row 1", "holds": 1,
                                 "kind": "old fact"}) + "\n")
    rules.write_text(json.dumps([{"question": fixtures.QUESTION, "steps": [
        {"call": "lcm_grep", "arguments": {"query": "beans"}}, {"reply": "row 1"}]}]))
    return SimpleNamespace(source=source, payloads=home / "lcm_payloads", cases=cases, rules=rules, turn=turn)


def fresh(script, tmp_path, name, mode, *arguments, stdin=None):
    """``script`` in a new process whose HOME is private and whose temp folder is the watched one; the product is
    loaded only by the command (or the gate) itself, as when it runs alone."""
    import subprocess
    import sys

    watched, home, out = tmp_path / f"temp-{name}", tmp_path / f"home-{name}", tmp_path / f"{name}.json"
    watched.mkdir(mode=0o700)
    home.mkdir(mode=0o700)
    env = {"PATH": "/usr/bin:/bin", "HOME": str(home), "HERMES_HOME": str(home), "TMPDIR": str(watched),
           "SQLITE_TMPDIR": str(watched), "PYTHONPATH": os.pathsep.join(
               [str(fixtures.REPO), *[p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]]),
           "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run([sys.executable, "-c", script, str(watched), str(out), mode, *map(str, arguments)],
                          input=stdin, env=env, cwd=fixtures.REPO, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.returncode
    return json.loads(out.read_text())


def test_no_text_of_a_store_reaches_a_temp_folder_stage_1_stage_2_and_read(tmp_path):
    """Point E: with the protection, nothing reaches the temp folder SQLite would use in stage 1, stage 2 with the
    gate, and ``read``; the control (the same run without the product's protection) puts files there."""
    store = spilling_store(tmp_path)

    def stages(name):
        built, out = tmp_path / f"built-{name}", tmp_path / f"run-{name}"
        return json.dumps({
            "stage 1": ["asof", "--store", str(store.source), "--payloads", str(store.payloads), "--cases",
                        str(store.cases), "--out", str(built), "--rule", str(run.Path(run.__file__).with_name("RULE.md"))],
            "stage 2": ["chain", "--built", str(built), "--cases", str(store.cases), "--out", str(out), "--reader",
                        "scripted", "--reader-script", str(store.rules), "--judge", "scripted"],
            "read": ["read", "--out", str(out)]})

    control = fresh(MAIN, tmp_path, "control", "product", stages("control"))
    assert control["stage 2"] == [True, 0], control  # the product's connections spill there without it, seen
    protected = fresh(MAIN, tmp_path, "protected", "on", stages("protected"))
    assert protected == {"stage 1": [False, 0], "stage 2": [False, 0], "read": [False, 0],  # each command succeeded
                         "the product's own name for connect is the protected one": True}


def test_the_gates_connections_keep_their_temporary_data_out_of_its_temp_folder(tmp_path):
    """Point E in the gate's own process: the temp folder the command line hands it gets nothing; the control
    (the gate without the product's protection) puts files there."""
    store = spilling_store(tmp_path)
    run.asof(store.source, store.payloads, store.cases, tmp_path / "built")
    spec, _, _ = fixtures.server_spec(tmp_path, run.folder(tmp_path / "built", store.turn), "A")
    calls = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
             *[{"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": "lcm_grep", "arguments": {
                 "query": query}}} for i, query in ((2, "beans"),)]]
    lines = "".join(json.dumps(call) + "\n" for call in calls)
    assert fresh(GATE, tmp_path, "gate-control", "product", spec, len(calls), stdin=lines) == [True, 0, True]
    run.Path(spec).with_name("gate-A.jsonl").unlink()  # the gate's log is made new by each server
    assert fresh(GATE, tmp_path, "gate-protected", "on", spec, len(calls), stdin=lines) == [False, 0, True]


def judged_item():
    return {"question": "q", "expected": "e", "stale": "", "reply": "r", "marks": list(marks.MARKS)}


def left_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def entries_of(path):
    """The list's entries by id: their lines, in order."""
    found = {}
    for line in left_lines(path):
        found.setdefault(line["entry"], []).append(line)
    return found


def place_of(place, home):
    return home / place["home_relative"] if "home_relative" in place else run.Path(place["path"])


def judge_on(tmp_path, places, rules=({"steps": [{"reply": "right"}]},)):
    judge = claude_route.ClaudeJudge(login(fake(tmp_path, judge_rules=list(rules)), places))
    judge.private = tmp_path / "private"
    judge.private.mkdir(mode=0o700)
    return judge


def saving(places, *, session=False, working=False, then=None):
    """A command line that saves its session, or leaves a file in its working folder, as it starts."""
    start = claude_route.Child.start

    def started(child, text, on_event):
        if session:
            folder = claude_route.session_folder(child.cwd, places.home)
            folder.mkdir(parents=True)
            (folder / "generated-session").write_text("generated")
        if working:
            (run.Path(child.cwd) / "generated-file").write_text("generated")
        result = start(child, text, on_event)
        if then:
            raise then
        return result

    return started


def states(lines):
    """The states of an entry's lines; a line that only adds a place to look at (a memory folder named by the first
    message, written as soon as it is known) has none and is left out here."""
    return [line.get("state") for line in lines if set(line) != {"entry", "look"}]


def test_what_the_command_line_leaves_is_listed_privately_and_nothing_is_deleted(tmp_path, places, monkeypatch):
    """Points 1 and 2: the folders this session owns are listed before its launch, pending (mode 600, one under the
    command line's home relative to it); a saved session fails the call and the entry stays pending; the tool
    deletes none of them."""
    judge = judge_on(tmp_path, places)
    with monkeypatch.context() as m:
        m.setattr(claude_route.Child, "start", saving(places, session=True, working=True))
        with pytest.raises(claude_route.RouteError, match="kept 1 files"):
            judge.mark(judged_item())
    still_hermetic(tmp_path)
    listed = judge.private / reader.LEFT
    [lines] = entries_of(listed).values()
    assert listed.stat().st_mode & 0o777 == 0o600 and states(lines) == ["pending"]
    assert [place["location"] for place in lines[0]["delete"]] == ["working folder", "temp folder", "session folder"]
    assert place_of(lines[0]["delete"][0], places.home).exists()  # nothing was deleted: the file is still there
    assert place_of(lines[0]["delete"][2], places.home).exists()
    assert str(places.home.resolve()) not in listed.read_text()


@pytest.mark.parametrize("end", ["stuck", "a failure after the launch"])
def test_an_end_that_is_not_clean_leaves_the_entry_pending(tmp_path, places, monkeypatch, end):
    """Point 2: a stuck child, or one that failed after its launch, leaves the entry pending, with no further
    write: the list was right before the launch."""
    judge = judge_on(tmp_path, places)
    with monkeypatch.context() as m:
        m.setattr(claude_route, "STOP_GRACE", (0.1, 0.1))
        if end == "stuck":
            m.setattr(claude_route.Child, "group_gone", lambda self, deadline: False)
        else:
            m.setattr(claude_route.Child, "start", saving(places, session=True, then=ValueError("generated")))
        with pytest.raises(reader.Stuck if end == "stuck" else claude_route.RouteError):
            judge.mark(judged_item())
    still_hermetic(tmp_path)
    [lines] = entries_of(judge.private / reader.LEFT).values()
    assert states(lines) == ["pending"]
    assert [place["location"] for place in lines[0]["delete"]] == ["working folder", "temp folder", "session folder"]


def test_the_entry_is_pending_before_the_launch_and_clean_after_a_clean_end(tmp_path, places, monkeypatch):
    """Point 2: the entry is written before the child exists, and marked clean once its folders are removed and
    nothing was kept; the record counts nothing."""
    judge = judge_on(tmp_path, places)
    seen, start = [], claude_route.Child.start

    def started(child, text, on_event):
        seen.append(left_lines(judge.private / reader.LEFT))
        return start(child, text, on_event)

    with monkeypatch.context() as m:
        m.setattr(claude_route.Child, "start", started)
        assert judge.mark(judged_item()) == "right"
    [[before]] = seen
    assert before["state"] == "pending" and len(before["delete"]) == 3
    assert states(left_lines(judge.private / reader.LEFT)) == ["pending", "clean"]
    assert "left_by_command_line" not in chain.audit_of(judge.private)


def test_a_list_that_cannot_be_written_refuses_the_session_before_its_launch(tmp_path, places):
    """Point 2: never silently: no list, no launch."""
    program = fake(tmp_path, judge_rules=[{"steps": [{"reply": "right"}]}])
    judge = claude_route.ClaudeJudge(login(program, places))
    judge.private = tmp_path / "missing" / "private"
    launched = len(records_of(program))
    with pytest.raises(claude_route.RouteError, match="could not be written"):
        judge.mark(judged_item())
    assert len(records_of(program)) == launched


def test_a_folder_that_existed_before_is_listed_to_look_at_never_to_delete(tmp_path, places):
    """Point 1: a memory folder the first message names, which existed before and holds a file, fails the call
    and is listed under ``look`` (existed before: look, do not delete), never under ``delete``."""
    memory = tmp_path / "memory-before"
    memory.mkdir()
    (memory / "generated").write_text("generated")
    judge = judge_on(tmp_path, places, [{"init": {"memory_paths": {"auto": str(memory)}}, "steps": [{"reply": "right"}]}])
    with pytest.raises(reader.RouteStop, match="memory folder"):  # the run's stop now (route stop, point 1)
        judge.mark(judged_item())
    [lines] = entries_of(judge.private / reader.LEFT).values()
    deleted = [place_of(place, places.home) for line in lines for place in line.get("delete", [])]
    looked = [place_of(place, places.home) for line in lines for place in line.get("look", [])]
    assert memory not in deleted and looked == [memory] and (memory / "generated").exists()


@pytest.mark.parametrize("end", ["stuck", "a failure after the launch"])
def test_a_session_folder_that_existed_before_is_on_the_list_from_the_start(tmp_path, places, monkeypatch, end):
    """Point A: a project-session folder that exists before the launch is in the pending entry, under ``look``
    (never under ``delete``), so a stuck end or a failure after the launch does not lose it."""
    judge = judge_on(tmp_path, places)
    existing = places.home / ".claude" / "projects" / "existed-before"
    existing.mkdir(parents=True)
    start = claude_route.Child.start

    def started(child, text, on_event):
        (existing / "generated-session").write_text("generated")  # the command line saves into it
        result = start(child, text, on_event)
        if end != "stuck":
            raise ValueError("generated")
        return result

    with monkeypatch.context() as m:
        m.setattr(claude_route, "STOP_GRACE", (0.1, 0.1))
        m.setattr(claude_route, "session_folder", lambda cwd, home: existing)
        m.setattr(claude_route.Child, "start", started)
        if end == "stuck":
            m.setattr(claude_route.Child, "group_gone", lambda self, deadline: False)
        with pytest.raises(reader.Stuck if end == "stuck" else claude_route.RouteError):
            judge.mark(judged_item())
    still_hermetic(tmp_path)
    [lines] = entries_of(judge.private / reader.LEFT).values()
    assert states(lines) == ["pending"]
    assert [place_of(place, places.home) for place in lines[0]["look"]] == [existing]
    assert [place["location"] for place in lines[0]["delete"]] == ["working folder", "temp folder"]


def test_a_set_up_check_left_stuck_stays_pending(tmp_path, places, monkeypatch):
    """Point B: a login check whose process group is not proven gone (``Stuck``) leaves its entry pending."""
    listed = tmp_path / "home-list.jsonl"

    def stuck(*args, **kwargs):
        raise reader.Stuck("a set-up check's process group is not proven gone")

    with monkeypatch.context() as m:
        m.setattr(claude_route, "_polled", stuck)
        with pytest.raises(reader.Stuck):
            claude_route.Account.check(fake(tmp_path), home=places.home, temp=places.temp, left=listed)
    assert [line.get("state") for line in left_lines(listed)] == ["pending"]


def test_a_half_written_line_never_stops_the_record_and_counts_as_pending(tmp_path):
    """Point C: an append that a full disk cut short leaves part of a line; the next append ends it first, and the
    count reads it as one session pending (a clean line cut short keeps its session pending)."""
    private = tmp_path / "private"
    private.mkdir()
    listed = private / reader.LEFT
    claude_route.note_left(listed, "a", tmp_path, "pending", delete=[("working folder", tmp_path / "a")])
    claude_route.note_left(listed, "b", tmp_path, "pending", delete=[("working folder", tmp_path / "b")])
    with open(listed, "a", encoding="utf-8") as stream:
        stream.write('{"entry": "b", "sta')  # the clean line of b, cut short
    claude_route.note_left(listed, "a", tmp_path, "clean")
    assert listed.read_text().splitlines()[-2:] == ['{"entry": "b", "sta', '{"entry": "a", "state": "clean"}']
    assert chain.audit_of(private)["left_by_command_line"] == 2  # b pending, and the line that cannot be read
    write = os.write
    with pytest.MonkeyPatch.context() as m:  # a full disk that takes only part of a line, with no error
        m.setattr(claude_route.os, "write", lambda descriptor, data: write(descriptor, data[:7]))
        with pytest.raises(OSError):  # a failed write: the session it was for is refused before its launch
            claude_route.note_left(listed, "c", tmp_path, "pending", delete=[("working folder", tmp_path / "c")])
    claude_route.note_left(listed, "c", tmp_path, "clean")  # the next append ends the cut line first
    assert listed.read_text().splitlines()[-2:] == ['{"entry', '{"entry": "c", "state": "clean"}']
    assert chain.audit_of(private)["left_by_command_line"] == 3


@pytest.mark.skipif(os.geteuid() == 0, reason="a folder's mode does not bind the superuser")
@pytest.mark.parametrize("check", ["the login check", "a session"])
def test_a_folder_whose_earlier_existence_cannot_be_told_is_only_looked_at(tmp_path, places, monkeypatch, check):
    """Round 4, point 1 (and 3): when the projects folder cannot be read, the tool cannot tell whether the session
    folder existed before: it is listed under look, never under delete, and the entry stays pending."""
    projects = places.home / ".claude" / "projects"
    projects.mkdir(parents=True)
    listed = tmp_path / "home-list.jsonl"
    judge = judge_on(tmp_path, places) if check == "a session" else None
    projects.chmod(0)
    try:
        with monkeypatch.context() as m:
            if check == "the login check":
                m.setattr(claude_route, "_polled", lambda *a, **k: (_ for _ in ()).throw(reader.Stuck("generated")))
                with pytest.raises(reader.Stuck):
                    claude_route.Account.check(fake(tmp_path), home=places.home, temp=places.temp, left=listed)
            else:
                with pytest.raises(claude_route.RouteError, match="could not be inspected"):
                    judge.mark(judged_item())
                listed = judge.private / reader.LEFT
    finally:
        projects.chmod(0o700)
    [lines] = entries_of(listed).values()
    assert states(lines) == ["pending"]
    assert [place["location"] for place in lines[0]["look"]] == ["session folder"]
    assert "session folder" not in [place["location"] for place in lines[0]["delete"]]


def test_a_memory_folder_named_by_the_first_message_is_listed_at_once(tmp_path, places, monkeypatch):
    """Round 4, point 2: the memory folder the first message names (outside the session folder) is on the list as
    soon as that message arrives, under look, so a stuck end after it does not lose it."""
    judge = judge_on(tmp_path, places)
    with monkeypatch.context() as m:
        m.setattr(claude_route, "STOP_GRACE", (0.1, 0.1))
        m.setattr(claude_route.Child, "group_gone", lambda self, deadline: False)
        with pytest.raises(reader.Stuck):
            judge.mark(judged_item())
    [lines] = entries_of(judge.private / reader.LEFT).values()
    assert states(lines) == ["pending"]
    assert [(place["location"], place.get("path")) for line in lines for place in line.get("look", [])] == [
        ("memory folder", "/nonexistent/fake/memory")]


def test_a_session_refused_before_its_launch_for_its_folder_stays_pending(tmp_path, places, monkeypatch):
    """Round 4, point 3: a session refused before its launch because its folder was not empty is not clean."""
    judge = judge_on(tmp_path, places)
    existing = places.home / ".claude" / "projects" / "existed-before"
    existing.mkdir(parents=True)
    (existing / "generated-session").write_text("generated")
    with monkeypatch.context() as m:
        m.setattr(claude_route, "session_folder", lambda cwd, home: existing)
        with pytest.raises(claude_route.RouteError, match="not empty"):
            judge.mark(judged_item())
    [lines] = entries_of(judge.private / reader.LEFT).values()
    assert states(lines) == ["pending"] and chain.audit_of(judge.private)["left_by_command_line"] == 1


def run_built(tmp_path):
    """The continued conversation built for one case (stage 1), as the route's tests build it."""
    from bench.instruments.memory_experiment import fixture

    base = tmp_path / "built-source"
    (base / "home").mkdir(mode=0o700, parents=True)
    info = fixture.continued(base / "store.sqlite3", base / "home")
    cases = base / "cases.jsonl"
    cases.write_text(json.dumps({"turn": info["turns"]["turn"], "question": fixtures.QUESTION, "expected": "row 1",
                                 "holds": 1, "kind": "old fact"}) + "\n", encoding="utf-8")
    run.asof(base / "store.sqlite3", base / "home" / "lcm_payloads", cases, base / "out")
    return SimpleNamespace(out=base / "out", cases=cases, turn=info["turns"]["turn"])


def pressure(monkeypatch, *levels):
    """A stand-in for the system's reading: the levels in turn (the last one repeats); the waits are short."""
    seen = []

    def read():
        seen.append(levels[min(len(seen), len(levels) - 1)])
        return seen[-1]

    monkeypatch.setattr(claude_route, "memory_pressure", read)
    monkeypatch.setattr(claude_route, "PRESSURE_POLL", 0.02)
    monkeypatch.setattr(claude_route, "POLL", 0.01)
    return seen


@pytest.mark.parametrize("levels", [(1,), (4, 2, 1)])
def test_the_memory_pressure_gate_waits_for_a_normal_reading(tmp_path, places, monkeypatch, levels):
    """Round 4, point 5: normal, the session runs; not normal, then normal, it runs after the wait."""
    judge = judge_on(tmp_path, places)
    judge.pressure_gate = True
    seen = pressure(monkeypatch, *levels)
    assert judge.mark(judged_item()) == "right" and seen == list(levels)


def test_the_memory_pressure_gate_stops_the_run_when_it_stays_high(tmp_path, places, monkeypatch, capsys):
    """Round 4, point 5: not normal for the whole wait: nothing is launched, the command exits 76 with its one line,
    as at a provider stop with its own word in the audit and no public record; the same command then continues."""
    built = run_built(tmp_path)
    program = fake(tmp_path, judge_rules=[{"steps": [{"reply": "right"}]}])
    argv = ["chain", "--built", str(built.out), "--cases", str(built.cases), "--out", str(tmp_path / "run"),
            "--reader", "claude-p", "--judge", "claude-p", "--claude", program, "--claude-home", str(places.home),
            "--claude-temp", str(places.temp), "--spacing", "0", "--memory-pressure-gate"]
    pressure(monkeypatch, 4)
    monkeypatch.setattr(claude_route, "PRESSURE_WAIT", 0.05)
    assert run.main(argv) == 76 and capsys.readouterr().err == reader.MemoryPressure.line + "\n"
    audit = json.loads((tmp_path / "run" / chain.PRIVATE / "audit.json").read_text())
    assert audit["last_provider_stop"] == {"error": "memory pressure"} and audit["provider_stops"]["reader"] == 1
    assert not (tmp_path / "run" / chain.PUBLIC).exists()
    assert not [r for r in records_of(program) if "-p" in r["args"]]  # nothing was launched
    pressure(monkeypatch, 1)
    assert run.main(argv) == 0
    record = chain.read.load_public(tmp_path / "run" / chain.PUBLIC, chain.RUN)
    assert record["complete"] and record["last_provider_stop"] == {"error": "memory pressure"}


def test_the_memory_pressure_gate_is_refused_without_a_reading(tmp_path, monkeypatch, capsys):
    """Round 4, point 5: where the system gives no reading the option refuses to start the run."""
    monkeypatch.setattr(claude_route, "memory_pressure", lambda: None)
    checked = []  # refused before the login check launches anything
    monkeypatch.setattr(claude_route.Account, "check", lambda *a, **k: checked.append(1))
    assert run.main(["chain", "--built", str(tmp_path), "--cases", str(tmp_path / "c"), "--out", str(tmp_path / "o"),
                     "--reader", "claude-p", "--judge", "claude-p", "--memory-pressure-gate"]) == 2
    assert capsys.readouterr().err == ("memory experiment failed: --memory-pressure-gate needs the system's memory "
                                       "pressure, and this system gives none\n") and not checked


def test_an_interrupt_ends_the_memory_pressure_wait(tmp_path, places, monkeypatch):
    """Round 4, point 5: a counted interrupt in the wait ends it like any pause; nothing is launched."""
    import signal
    import time

    judge = judge_on(tmp_path, places)
    judge.pressure_gate = True
    pressure(monkeypatch, 4)
    monkeypatch.setattr(claude_route, "memory_pressure", lambda: signal.raise_signal(signal.SIGINT) or 4)
    launched = []
    monkeypatch.setattr(claude_route.Child, "start", lambda *a: launched.append(1))
    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        judge.mark(judged_item())
    assert not launched and time.monotonic() - started < 5


def test_the_export_limit_stops_the_run_before_any_session(tmp_path, capsys):
    """Round 4, point 6: an export over --max-export-bytes stops the run before any session, exit 77 and one line
    of numbers; one under or at the limit runs."""
    built = run_built(tmp_path)
    rules = tmp_path / "rules.json"
    rules.write_text(json.dumps([{"question": fixtures.QUESTION, "steps": [{"reply": "row 1"}]}]), encoding="utf-8")

    def chained(name, limit):
        return run.main(["chain", "--built", str(built.out), "--cases", str(built.cases), "--out", str(tmp_path / name),
                         "--reader", "scripted", "--reader-script", str(rules), "--judge", "scripted",
                         "--max-export-bytes", str(limit)])

    assert chained("first", 10 ** 12) == 0
    size = (tmp_path / "first" / chain.PRIVATE / f"export-{built.turn}.jsonl").stat().st_size
    capsys.readouterr()
    assert [chained(name, limit) for name, limit in (("under", size + 1), ("equal", size))] == [0, 0]
    assert chained("over", size - 1) == 77
    assert capsys.readouterr().err == (f"memory experiment stopped: a moment's export is {size} bytes, over the limit "
                                       f"of {size - 1} bytes\n")
    assert not list((tmp_path / "over" / chain.PRIVATE / chain.CASES).iterdir())  # no case was run
    assert not (tmp_path / "over" / chain.PUBLIC).exists()


def test_the_command_line_route_never_loads_the_export(tmp_path, places, monkeypatch):
    """Round 4, point 7: on the command-line route the main process builds and checks the export but never loads
    its records (the tool server reads the file); the scripted route still does."""
    built = run_built(tmp_path)
    judge = judge_on(tmp_path, places)
    loaded, load = [], prompt.load_export
    monkeypatch.setattr(prompt, "load_export", lambda path: loaded.append(path) or load(path))
    chain.chain(built.out, built.cases, tmp_path / "run", claude_route.ClaudeReader(judge.account), judge)
    assert not loaded and (tmp_path / "run" / chain.PRIVATE / f"export-{built.turn}.jsonl").exists()
    rules = tmp_path / "rules.json"
    rules.write_text(json.dumps([{"question": fixtures.QUESTION, "steps": [{"reply": "row 1"}]}]), encoding="utf-8")
    assert run.main(["chain", "--built", str(built.out), "--cases", str(built.cases), "--out", str(tmp_path / "s"),
                     "--reader", "scripted", "--reader-script", str(rules), "--judge", "scripted"]) == 0
    assert len(loaded) == 2  # the scripted route: the case's moment and the controls'


@pytest.mark.parametrize("text", ["", '{"id": 1}\n{"id": 2}\n', '{"id": 1}\n{"id": 2}', "x" * (3 << 20)])
def test_the_streamed_hash_is_the_whole_files_hash(tmp_path, text):
    """Round 4, point 8: the export's hash read in blocks equals the hash of the whole file: empty, whole lines,
    a last line without its newline, and more than one block."""
    import hashlib

    path = tmp_path / "export.jsonl"
    path.write_text(text, encoding="utf-8")
    assert prompt.file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def old_export_parse(path, expected):
    """Arm G's tool server's parse before round 5 (the whole file's bytes, text, lines and records at once), kept
    here only to compare the line-by-line reading with."""
    import hashlib

    data = open(path, "rb").read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError("the export is not the one the chain checked")
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def parsed(parse, path, expected):
    try:
        return ["records", parse(path, expected)]
    except Exception as error:  # noqa: BLE001 - both refuse, with the same kind of error
        return ["refused", type(error).__name__, str(error) if isinstance(error, RuntimeError) else ""]


WRITTEN = {  # what the writer can make (json.dumps, ensure_ascii=False, one record and "\n" a line) ...
    "whole lines": '{"text": "a"}\n{"text": "b"}\n',
    "an empty export": "",
    "a carriage return inside a string (written escaped)": json.dumps({"text": "a\rb"}) + "\n",
    "U+2028 inside a string (written raw)": json.dumps({"text": "a\u2028b"}, ensure_ascii=False) + "\n",
    "U+2029 inside a string (written raw)": json.dumps({"text": "a\u2029b"}, ensure_ascii=False) + "\n",
    "U+0085 inside a string (written raw)": json.dumps({"text": "a\x85b"}, ensure_ascii=False) + "\n",
    "a very long line": json.dumps({"text": "generated " * 600_000}) + "\n",
}
MADE = {  # ... and what it never makes
    "no final newline": '{"text": "a"}\n{"text": "b"}',
    "blank lines": '{"text": "a"}\n\n   \n{"text": "b"}\n',
    "a raw carriage return between records and a CRLF end": '{"text": "a"}\r{"text": "b"}\r\n',
    "a raw carriage return inside a string": '{"text": "a\rb"}\n',
}


@pytest.mark.parametrize("name", [*WRITTEN, *MADE, "bytes that are not UTF-8", "a wrong hash"])
def test_the_servers_line_by_line_reading_gives_todays_records(tmp_path, name):
    """Round 5, points 1 and 7: arm G's tool server reads the export one line at a time; where today's parse reads
    it, the records are the same; where today's parse refuses a line the writer wrote with U+0085, U+2028 or U+2029
    raw in a string, the record is the one written; where it refuses for any other reason, both refuse alike."""
    import hashlib

    from bench.instruments.memory_experiment import gate_server

    path = tmp_path / "export.jsonl"
    path.write_bytes(b'{"text": "\xff"}\n' if name.startswith("bytes") else (
        WRITTEN | MADE | {"a wrong hash": WRITTEN["whole lines"]})[name].encode("utf-8"))
    expected = "0" * 64 if name == "a wrong hash" else hashlib.sha256(path.read_bytes()).hexdigest()
    if "(written raw)" in name:
        assert parsed(old_export_parse, path, expected)[:2] == ["refused", "JSONDecodeError"]
        assert parsed(gate_server.export_records, path, expected) == ["records", [json.loads(WRITTEN[name])]]
    else:
        assert parsed(gate_server.export_records, path, expected) == parsed(old_export_parse, path, expected)


def test_the_servers_reading_of_a_real_export_gives_todays_records(tmp_path):
    """Round 5, point 1, on an export the writer made from a generated store."""
    import hashlib

    from bench.instruments.memory_experiment import gate_server

    built = run_built(tmp_path)
    path = prompt.export(prompt.Moment.from_folder(run.folder(built.out, built.turn)), tmp_path / "export.jsonl")
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    records = gate_server.export_records(path, expected)
    assert records and records == old_export_parse(path, expected)


@pytest.mark.parametrize("text", ["", '{"id": 1}\n{"id": 2}\n', '{"id": 1}\n{"id": 2}',
                                  "".join(json.dumps({"id": i, "text": "x" * 5000}) + "\n" for i in range(2000))])
def test_the_servers_streamed_hash_is_the_whole_files_hash(tmp_path, text):
    """Round 5, point 2: the server's hash, taken while it reads, accepts exactly the whole file's hash (empty,
    whole lines, no final newline, many blocks); one other hash still refuses before a record is used."""
    import hashlib

    from bench.instruments.memory_experiment import gate_server

    path = tmp_path / "export.jsonl"
    path.write_text(text, encoding="utf-8")
    whole = hashlib.sha256(path.read_bytes()).hexdigest()
    assert gate_server.export_records(path, whole) == old_export_parse(path, whole)
    with pytest.raises(RuntimeError, match="not the one the chain checked"):
        gate_server.export_records(path, whole[:-1] + ("0" if whole[-1] != "0" else "1"))


LINE_ENDS = {"U+0085": "\x85", "U+2028": "\u2028", "U+2029": "\u2029", "U+000B": "\x0b", "U+000C": "\x0c",
             "U+001C": "\x1c", "U+001D": "\x1d", "U+001E": "\x1e"}  # what str.splitlines ends a line at, \n and \r aside


def test_a_store_text_holding_any_line_end_reaches_arm_g_whole(tmp_path):
    """Round 5, point 7: messages holding each character that ``str.splitlines`` takes for a line end: stage 2's
    export keeps them (the writer leaves U+0085, U+2028 and U+2029 raw and escapes the rest), arm G's tool server
    finds each message by search and returns it with its character intact, and the scripted route's reader reads
    the same records."""
    import hashlib
    import sqlite3
    from contextlib import closing

    from bench.instruments.memory_experiment import gate_server

    built = run_built(tmp_path)
    source = tmp_path / "built-source"
    with closing(sqlite3.connect(source / "store.sqlite3")) as db, db:
        rows = [r for (r,) in db.execute("SELECT store_id FROM messages WHERE store_id < ? ORDER BY store_id",
                                          (built.turn,))][:len(LINE_ENDS)]
        for store_id, (name, end) in zip(rows, LINE_ENDS.items()):
            db.execute("UPDATE messages SET content = ? WHERE store_id = ?",
                       (f"zqlineend{name[2:].lower()} before{end}after", store_id))
    run.asof(source / "store.sqlite3", source / "home" / "lcm_payloads", built.cases, tmp_path / "again")
    folder = run.folder(tmp_path / "again", built.turn)
    export = prompt.export(prompt.Moment.from_folder(folder), tmp_path / "export.jsonl")
    raw = export.read_text(encoding="utf-8")
    assert {name for name, end in LINE_ENDS.items() if end in raw} == {"U+0085", "U+2028", "U+2029"}  # left raw
    expected = hashlib.sha256(export.read_bytes()).hexdigest()
    assert gate_server.export_records(export, expected) == prompt.load_export(export)  # the scripted route's reader
    spec, _, _ = fixtures.server_spec(tmp_path, folder, "G", export=export)
    server = fixtures.Protocol(spec)
    try:
        server.ask("initialize")
        for name, end in LINE_ENDS.items():  # the search finds it (its snippet folds white space); read returns it
            text, error = server.call("search", {"query": f"zqlineend{name[2:].lower()}"})
            assert not error and json.loads(text)["total"] == 1, name
            found = json.loads(text)["hits"][0].split(" \u00b7 ")[0]
            text, error = server.call("read", {"id": found})
            assert not error and f"before{end}after" in json.loads(text)["content"], name
    finally:
        server.close()


def test_no_new_line_split_reads_the_export():
    """Round 5, point 7: the export's readers split records at the newline byte; a ``splitlines`` in the tool's
    code is allowed only where it is now (the server's reading of a line that is not one document, and the private
    list, which is written ASCII only), so that a new one fails here."""
    from pathlib import Path

    found = {path.name: path.read_text(encoding="utf-8").count(".splitlines(")
             for path in Path(run.__file__).parent.glob("*.py")}
    assert {name: n for name, n in found.items() if n} == {"gate_server.py": 1, "chain.py": 1}


def test_a_repeated_judging_the_pressure_gate_stops_counts_no_repeat(built, tmp_path, places, monkeypatch):
    """Round 5, point 4: a judging done again that the memory-pressure gate stops before its launch counts no
    repeat; the count is what it is without the gate."""
    program = fake(tmp_path, [{"steps": [{"reply": "row 9"}]}], [{"steps": [{"reply": "invalid"}]}])
    route = claude_route.ClaudeReader(login(program, places))
    out = tmp_path / "run"
    first = chain.chain(built.base / "built", built.path, out, route, claude_route.ClaudeJudge(route.account))
    failures = sum(e.get("outcome") == "judge error" for c in first["cases"] for e in c["arms"].values())
    assert failures
    with monkeypatch.context() as m:
        pressure(m, 4)
        m.setattr(claude_route, "PRESSURE_WAIT", 0.05)
        with pytest.raises(reader.MemoryPressure):
            chain.chain(built.base / "built", built.path, out, route,
                        claude_route.ClaudeJudge(route.account, pressure_gate=True))
    assert chain.load(out / chain.PRIVATE / "audit.json").get("judgings_repeated", 0) == 0
    again = chain.chain(built.base / "built", built.path, out, route, claude_route.ClaudeJudge(route.account))
    assert again["judgings_repeated"] == failures


def test_the_pressure_wait_is_elapsed_time(tmp_path, places, monkeypatch):
    """Round 5, point 5: the gate's wait is elapsed time on the monotonic clock: a reading that takes long cannot
    stretch it past the limit."""
    import time

    judge = judge_on(tmp_path, places)
    judge.pressure_gate = True
    readings = []
    pressure(monkeypatch, 4)
    monkeypatch.setattr(claude_route, "memory_pressure", lambda: readings.append(time.sleep(0.2)) or 4)
    monkeypatch.setattr(claude_route, "PRESSURE_WAIT", 0.5)
    started = time.monotonic()
    with pytest.raises(reader.MemoryPressure):
        judge.mark(judged_item())
    assert time.monotonic() - started < 1.5 and len(readings) <= 4


def test_a_normal_reading_after_the_gate_s_deadline_stops_the_run(tmp_path, places, monkeypatch):
    """Last round, point 1: not normal until just past the deadline, then normal: the run stops, nothing is
    launched; the wait before the next reading is capped by the time left."""
    import time

    judge = judge_on(tmp_path, places)
    judge.pressure_gate = True
    seen = pressure(monkeypatch, 4, 1)
    monkeypatch.setattr(claude_route, "PRESSURE_POLL", 5)
    monkeypatch.setattr(claude_route, "PRESSURE_WAIT", 0.2)
    launched = []

    def launch(*args):
        launched.append(1)
        raise RuntimeError("generated: a launch")

    monkeypatch.setattr(claude_route.Child, "__init__", launch)
    started = time.monotonic()
    with pytest.raises(reader.MemoryPressure):
        judge.mark(judged_item())
    assert seen == [4, 1] and not launched and time.monotonic() - started < 2


@pytest.mark.parametrize("end", ["counted", "a stuck first wait"])
def test_a_memory_folder_whose_line_fails_stops_the_session(tmp_path, places, monkeypatch, end):
    """Last round, point 2: the pending line was written, the memory folder's line was not: the handler fails, the
    child is stopped, the session is a failure and its entry stays pending; the end lists the folder, also for a
    launched child that was not counted."""
    memory = tmp_path / "memory-outside"
    memory.mkdir()
    judge = judge_on(tmp_path, places, [{"init": {"memory_paths": {"auto": str(memory)}}, "steps": [{"reply": "right"}]}])
    note, wait, failed, waits = claude_route.note_left, claude_route.Child.wait, [], []

    def noted(path, entry, home, state=None, **found):
        if not failed and ("memory folder", os.path.realpath(memory)) in [place[:2] for place in found.get("look", [])]:
            failed.append(1)
            raise OSError("generated")
        return note(path, entry, home, state, **found)

    def waited(child, deadline):
        waits.append(wait(child, deadline))  # the child's end is read: the first one then raises in its place
        if end != "counted" and len(waits) == 1:
            raise reader.Stuck("generated")
        return waits[-1]

    monkeypatch.setattr(claude_route, "note_left", noted)
    monkeypatch.setattr(claude_route.Child, "wait", waited)
    counted = end == "counted"  # a counted end fails for its handler; the stuck one raises its own Stuck
    with pytest.raises(claude_route.RouteError if counted else reader.Stuck,
                       match="failed on an event" if counted else "generated"):
        judge.mark(judged_item())
    [lines] = entries_of(judge.private / reader.LEFT).values()
    assert failed and states(lines) == ["pending"]
    assert [place_of(place, places.home) for line in lines for place in line.get("look", [])] == [
        run.Path(os.path.realpath(memory))]  # by its real path


def test_the_login_check_lists_its_own_folder(tmp_path, places):
    """Point 2: the login and version checks make a working folder (and the command line may make its session
    folder): listed pending before, clean after, in the list it is given (the isolated home's, from run.py)."""
    listed = tmp_path / "home-list.jsonl"
    claude_route.Account.check(fake(tmp_path), home=places.home, temp=places.temp, left=listed)
    lines = left_lines(listed)
    assert states(lines) == ["pending", "clean"]
    assert [place["location"] for place in lines[0]["delete"]] == ["working folder", "session folder"]


@pytest.mark.parametrize("where, fails", [("working", False), ("session", True)])
def test_a_file_left_in_the_working_folder_is_listed_and_a_saved_session_fails(tmp_path, places, monkeypatch,
                                                                                 where, fails):
    """Point 3, both halves: a file left in the working or temp folder does not fail the session; it stays listed
    (owned, to delete) and counted. A file saved as a session (or as a memory) fails it."""
    judge = judge_on(tmp_path, places)
    with monkeypatch.context() as m:
        m.setattr(claude_route.Child, "start", saving(places, **{where: True}))
        if fails:
            with pytest.raises(claude_route.RouteError, match="kept 1 files"):
                judge.mark(judged_item())
        else:
            assert judge.mark(judged_item()) == "right"
    assert chain.audit_of(judge.private)["left_by_command_line"] == 1
    [lines] = entries_of(judge.private / reader.LEFT).values()
    assert states(lines) == ["pending"]


def test_the_record_counts_the_entries_that_are_not_clean(tmp_path):
    """Point 2: counted in the audit and the reading, never named."""
    from bench.instruments.memory_experiment import reading

    private = tmp_path / "private"
    private.mkdir()
    (private / reader.LEFT).write_text("".join(json.dumps(line) + "\n" for line in [
        {"entry": "a", "state": "pending", "delete": []}, {"entry": "b", "state": "pending", "delete": []},
        {"entry": "c", "state": "pending", "delete": []}, {"entry": "c", "state": "clean"}]))
    audit = chain.audit_of(private)
    assert audit["left_by_command_line"] == 2
    record = {"reader": "claude-p", "judge": "claude-p", "counter": "exact", "window": 1, "answers": 1, "cases": [],
              **audit}
    assert "Left by the command line: 2 sessions" in reading.render(record)


def status_error(status):
    return {"event": {"type": "assistant", "api_error_status": status,
                      "message": {"content": [{"type": "text", "text": "API Error"}]}}}


@pytest.mark.parametrize("route", ["reader", "judge"])
def test_a_session_cause_wins_over_a_later_provider_status_without_a_result(built, tmp_path, places, route):
    """Point 4: a status-only error of the session's own kind (400) followed by a provider's (429), with no
    result, is the session's failure, as with a result; never a provider stop."""
    rule = {"steps": [status_error(400), status_error(429)]}
    events = [{"type": "system", "subtype": "init"}, status_error(400)["event"], status_error(429)["event"]]
    assert claude_route.classify(SimpleNamespace(events=events))[0] == "session"
    if route == "reader":
        assert session_of(tmp_path, places, built, [rule], seconds=10)[0][0] == "route error"
    else:
        with pytest.raises(claude_route.RouteError):
            judge_on(tmp_path, places, [rule]).mark(judged_item(), seconds=10)


needs_permissions = pytest.mark.skipif(os.geteuid() == 0, reason="a folder's mode does not bind the superuser")


@needs_permissions
def test_a_folder_that_cannot_be_read_is_never_empty(tmp_path, places):
    """Point 4: a memory folder the command line names that cannot be listed (mode 0300, holding a file) fails
    the call: an inspection that could not look is not "empty"."""
    memory = tmp_path / "memory"
    memory.mkdir()
    (memory / "generated").write_text("generated")
    memory.chmod(0o300)
    try:
        with pytest.raises(OSError):
            claude_route.count_files(memory)
        assert claude_route.count_files(tmp_path / "missing") == 0
        judge = claude_route.ClaudeJudge(login(fake(tmp_path, judge_rules=[{
            "init": {"memory_paths": {"auto": str(memory)}}, "steps": [{"reply": "pass"}]}]), places))
        with pytest.raises(reader.RouteStop, match="memory folder"):  # the run's stop now (route stop)
            judge.mark({**judged_item(), "marks": ["pass"]})
    finally:
        memory.chmod(0o700)


@needs_permissions
def test_a_session_folder_that_cannot_be_read_after_the_run_fails_the_call(tmp_path, places, monkeypatch):
    """Point 4: after the run, a session folder that cannot be walked fails the call as a failed inspection."""
    judge = claude_route.ClaudeJudge(login(fake(tmp_path, judge_rules=[{"steps": [{"reply": "right"}]}]), places))
    start, made = claude_route.Child.start, []

    def unreadable(child, text, on_event):
        folder = claude_route.session_folder(child.cwd, places.home)
        folder.mkdir(parents=True)
        (folder / "generated").write_text("generated")
        folder.chmod(0o300)
        made.append(folder)
        return start(child, text, on_event)

    try:
        with monkeypatch.context() as m:
            m.setattr(claude_route.Child, "start", unreadable)
            with pytest.raises(claude_route.RouteError, match="could not be inspected"):
                judge.mark(judged_item())
    finally:
        for folder in made:
            folder.chmod(0o700)
    still_hermetic(tmp_path)


@pytest.mark.parametrize("argv", [["read", "--out", "{p}", "--person", "x", "{p}/sheet"],
                                  ["chain", "--built", "{p}", "--cases", "{p}", "--out", "{p}", "--reader", "{p}",
                                   "--judge", "scripted"],
                                  ["chain", "--built", "{p}", "--cases", "{p}", "--out", "{p}", "--reader", "scripted",
                                   "--judge", "scripted", "--window", "{p}"]],
                         ids=["an extra path", "a choice", "a number"])
def test_an_argument_error_prints_no_value(tmp_path, capsys, argv):
    """Point 5: a usage error is one fixed line and exit code 2; the value given (here a path) is never echoed."""
    path = str(tmp_path / "generated-private-path")
    with pytest.raises(SystemExit) as end:
        run.main([part.replace("{p}", path) for part in argv])
    printed = capsys.readouterr()
    assert end.value.code == 2 and "generated-private-path" not in printed.out + printed.err
    assert printed.err == "memory experiment: the command's arguments are not valid; see --help\n"


def test_git_reads_no_configuration_of_the_operator(tmp_path, monkeypatch):
    """Point 6: a broken system, global or XDG Git configuration of the surrounding environment changes nothing."""
    expected = chain.checkout_commit()
    if expected is None:
        pytest.skip("outside a Git checkout")
    broken = tmp_path / "broken-config"
    broken.write_text("invalid [example\n")
    (tmp_path / "xdg" / "git").mkdir(parents=True)
    (tmp_path / "xdg" / "git" / "config").write_text("invalid [example\n")
    (tmp_path / "cli-home" / ".gitconfig").write_text("invalid [example\n")
    with monkeypatch.context() as m:
        for name in ("GIT_CONFIG_NOSYSTEM", "GIT_CONFIG_GLOBAL"):
            m.delenv(name, raising=False)
        m.setenv("GIT_CONFIG_SYSTEM", str(broken))
        m.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
        assert chain.checkout_commit() == expected
    still_hermetic(tmp_path)


def test_a_first_message_that_says_it_was_not_served_by_anthropic_fails(tmp_path, places):
    """Point 7: ``served_by_anthropic``, when present, must be true (319 real first messages: all true)."""
    init = {"type": "system", "subtype": "init", "tools": [], "mcp_servers": [], "model": claude_route.MODEL,
            "permissionMode": "dontAsk", "apiKeySource": "none", "cwd": str(tmp_path)}
    assert claude_route.proof({**init, "served_by_anthropic": True}, tools=[], servers=[], cwd=tmp_path) is None
    assert claude_route.proof(init, tools=[], servers=[], cwd=tmp_path) is None
    assert "served_by_anthropic" in claude_route.proof({**init, "served_by_anthropic": False}, tools=[], servers=[],
                                                       cwd=tmp_path)
    judge = claude_route.ClaudeJudge(login(fake(tmp_path, judge_rules=[{
        "init": {"served_by_anthropic": False}, "steps": [{"reply": "pass"}]}]), places))
    with pytest.raises(reader.RouteStop, match="provider"):  # the run's stop now (route stop)
        judge.mark({**judged_item(), "marks": ["pass"]})


ANSWERED = {"type": "assistant", "message": {"content": [{"type": "text", "text": "row 1"}]}}
FAILED_RESULT = {"type": "result", "subtype": "error_during_execution", "is_error": True}


@pytest.mark.parametrize("status, kind, result", [
    *[(status, "provider", None) for status in (429, 529, 401, 403)],
    *[(status, "session", None) for status in (400, 404, 413, 422)],
    *[(status, "provider", FAILED_RESULT) for status in (429, 529, 401, 403)]])
def test_an_assistant_error_with_a_status_and_no_word_is_evidence(status, kind, result):
    """Row 54: an assistant error with a status and no error word is evidence of its kind, with no result or with
    a generic failed result, and it is not the model's last output."""
    error = {"type": "assistant", "api_error_status": status,
             "message": {"content": [{"type": "text", "text": "API Error"}]}}
    events = [{"type": "system", "subtype": "init"}, ANSWERED, error, *([result] if result else [])]
    found, details = claude_route.classify(SimpleNamespace(events=events))
    assert found == kind and details.get("status") == status


ROUTE_CHECKS = [  # one per kind of check of the first message, and the word of its stop
    ({"served_by_anthropic": False}, "provider"), ({"model": "claude-generated-other"}, "model"),
    ({"apiKeySource": "ANTHROPIC_API_KEY"}, "key source"), ({"permissionMode": "default"}, "permission"),
    ({"tools": ["Bash", "mcp__store__lcm_grep"]}, "tools"),
    ({"mcp_servers": [{"name": "store", "status": "connected"}, {"name": "o", "status": "connected"}]}, "servers"),
    ({"cwd": "/"}, "working folder"), ({"original_cwd": "/"}, "working folder"),
    ({"memory_paths": {"auto": 5}}, "memory folder"), ({"plugins": ["mine@market"]}, "settings"),
    ({"plugins": ["loose"]}, "settings"), ({"agents": [{"name": "my-agent"}]}, "settings"),
    ({"agents": ["claude", "my-agent"]}, "settings"), ({"additional_directories": ["/x"]}, "settings"),
    ({"plugins": [{"name": "u", "path": "/u", "source": "u@market"}]}, "settings"),
    ({"hooks": {"PreToolUse": ["x"]}}, "fields"), ({"claude_md_files": []}, "fields"), ("apiKeySource", "fields")]


@pytest.mark.parametrize("init, word", ROUTE_CHECKS, ids=lambda value: re.sub(r"\W+", "_", json.dumps(value))[:40])
def test_a_first_message_that_fails_its_proof_stops_the_run(built, tmp_path, places, init, word):
    """Route order, point 1: a first message that fails any check is the route's failure, not the session's: the
    run's stop (code 78) with the word of the check, never a value."""
    rule = {"drop": [init], "steps": [{"reply": "row 1"}]} if isinstance(init, str) else {
        "init": init, "steps": [{"reply": "row 1"}]}
    with pytest.raises(reader.RouteStop) as stop:
        session_of(tmp_path, places, built, [rule])
    assert (stop.value.word, stop.value.code) == (word, 78) and stop.value.usage is not None
    assert str(stop.value) == stop.value.line and "my-agent" not in stop.value.line and "/" not in stop.value.word
    (tmp_path / "judge").mkdir()
    judge = judge_on(tmp_path / "judge", places, [rule])  # the judge's first message is proved the same way
    with pytest.raises(reader.RouteStop, match=re.escape(word)):
        judge.mark(judged_item())


@pytest.mark.parametrize("model, stops", [("claude-generated-other", True), ("<synthetic>", True),
                                          (claude_route.MODEL, False), (7, True)])
def test_a_message_of_another_model_stops_the_run(built, tmp_path, places, model, stops):
    """Route order, point 2 (and 2x of its review): every assistant message names the pinned model, or the command
    line's own marker on an error message it wrote itself; another model, or the marker on a message that carries no
    error, is unsound and stops the run with the word "model"."""
    rule = {"steps": [{"call": "mcp__store__lcm_grep", "arguments": {"query": "beans"}},
                      {"reply": "row 1", "message": {"model": model}}]}
    if stops:
        with pytest.raises(reader.RouteStop, match="model"):
            session_of(tmp_path, places, built, [rule])
        (tmp_path / "judge").mkdir()
        judge = judge_on(tmp_path / "judge", places, [{"steps": [{"reply": "right", "message": {"model": model}}]}])
        with pytest.raises(reader.RouteStop, match="model"):
            judge.mark(judged_item())
    else:
        assert session_of(tmp_path, places, built, [rule])[0][:2] == ("reply", "row 1")
    assert claude_route.stream_fault(SimpleNamespace(
        events=[{"type": "assistant", "message": {"model": model}}], crashed=None, failed=None, artifact_error=None,
        undelivered=False, bad_bytes=0, bad_lines=0)) == ("a message came from another model" if stops else None)
    for error in ({"error": "model_not_found"}, {"api_error_status": 404}):  # the marker on an error message: allowed
        assert not claude_route.other_model({"type": "assistant", "message": {"model": "<synthetic>"}, **error})


def test_a_route_stop_stops_the_whole_invocation(built, tmp_path, places, monkeypatch, capsys):
    """Route order, point 1, the reviewer's shape: a first message that says it was not served by the provider.
    The first reader session stops the run: exit 78 and the one fixed line, no public record, nothing more
    launched (no other arm, no control, no judge), counted under its own key and abandoned under its own word; the
    same command does the case again whole once the route is right."""
    rules = [{"if": prompt.CONTROL, "steps": [{"reply": "2026-01-01"}]},
             {"init": {"served_by_anthropic": False}, "steps": [{"reply": "row 9"}]}]
    program = fake(tmp_path, rules, [{"steps": [{"reply": "right"}]}])
    account = login(program, places)
    route, judge = claude_route.ClaudeReader(account), claude_route.ClaudeJudge(account)
    out = tmp_path / "run"
    monkeypatch.setattr(run, "READERS", {"claude-p": lambda *_: route})
    monkeypatch.setattr(run, "JUDGES", {"claude-p": lambda *_: judge})
    args = ["chain", "--built", str(built.base / "built"), "--cases", str(built.path), "--out", str(out),
            "--reader", "claude-p", "--judge", "claude-p", "--spacing", "0"]
    assert run.main(args) == 78
    captured = capsys.readouterr()
    assert not captured.out and captured.err == reader.RouteStop("provider").line + "\n"
    assert not (out / chain.PUBLIC).exists() and not list((out / chain.PRIVATE / chain.CASES).glob("case-*.json"))
    assert len([r for r in records_of(program) if "-p" in r["args"]]) == 1  # the one session, nothing after it
    audit = chain.load(out / chain.PRIVATE / "audit.json")
    assert audit["route_stops"] == {k: int(k == "reader") for k in chain.KINDS_OF_SESSION}
    assert audit["last_route_stop"] == {"check": "provider"} and "provider_stops" not in audit
    assert [item["entry"]["outcome"] for item in chain.load(out / chain.PRIVATE / "abandoned.json")] == ["route stop"]
    rules[1].pop("init")
    fake(tmp_path, rules, [{"steps": [{"reply": "right"}]}])
    assert run.main(args) == 0
    record = chain.load(out / chain.PUBLIC)
    assert record["complete"] and record["route_stops"]["reader"] == 1 and record["last_route_stop"] == {
        "check": "provider"} and record["abandoned"]["outcomes"] == {"route stop": 1}
    assert record["sessions_started"]["reader"] == record["sessions_counted"]["reader"] + 1


@pytest.mark.parametrize("where", ["session folder", "memory folder"])
def test_a_place_to_look_at_records_its_files_and_the_launch(tmp_path, places, monkeypatch, where):
    """Route order, point 3: a place only to look at is listed with the files it held when listed and the launch's
    second; the README's command (macOS) lists the files newer than it, which the reader then opens one by one."""
    import subprocess
    import time

    memory = tmp_path / "memory"
    place = tmp_path / "session-before" if where == "session folder" else memory
    place.mkdir()
    judge = judge_on(tmp_path, places, [{"init": {"memory_paths": {"auto": str(memory)}},
                                         "steps": [{"reply": "right"}]}])
    if where == "session folder":  # a session folder that existed before the launch (empty, or no launch)
        monkeypatch.setattr(claude_route, "session_folder", lambda cwd, home: place)
    wait = claude_route.Child.wait

    def waited(child, deadline):
        ended = wait(child, deadline)
        (place / "made-by-the-run").write_text("generated")  # the command line saved a file there
        return ended

    monkeypatch.setattr(claude_route.Child, "wait", waited)
    with pytest.raises(claude_route.RouteError, match="kept"):
        judge.mark(judged_item())
    [lines] = entries_of(judge.private / reader.LEFT).values()
    [looked] = [p for line in lines for p in line.get("look", []) if p["location"] == where and "since" in p]
    assert looked["files"] == 0 and isinstance(looked["since"], int) and looked["since"] <= time.time()
    assert states(lines) == ["pending"]
    readme = run.Path(run.__file__).with_name("README.md").read_text()
    assert "remove only a file that holds the run's own text" in " ".join(readme.split())
    if sys.platform == "darwin":  # the README's own command, as written there
        command = re.search(r'`(find "\$PLACE" -type f -newerBt .+?)`', " ".join(readme.split())).group(1)
        listed = subprocess.run(["/bin/bash", "-c", command], capture_output=True, text=True, env={
            "PATH": "/usr/bin:/bin", "PLACE": str(place), "SINCE": str(looked["since"])}).stdout.split()
        assert listed == [str(place / "made-by-the-run")]


def test_an_interrupt_before_the_handler_ends_with_the_fixed_line(tmp_path, monkeypatch, capsys):
    """Route order, point 4: an interrupt at argument parsing (before the run's handler, any command, ``read``
    included) ends with the fixed interrupt line and 130, no trace and no path."""
    def interrupted(self, *args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(run.Parser, "parse_args", interrupted)
    for command in (["read", "--out", str(tmp_path)], ["chain", "--built", str(tmp_path)]):
        assert run.main(command) == 130
        captured = capsys.readouterr()
        assert captured.err == "memory experiment interrupted; run the same command to continue the run\n"
        assert not captured.out and str(tmp_path) not in captured.err


@pytest.mark.skipif(not os.path.exists("/usr/bin/sqlite3"), reason="the SQLite command line is not here")
@pytest.mark.parametrize("version, shown", [("12", "integrity ok; schema version 12\n"),
                                            ("generated marker", "the SQLite check failed\n"),
                                            (None, "the SQLite check failed\n"),
                                            ("1234567890", "the SQLite check failed\n"),
                                            ("12\x00generated marker", "the SQLite check failed\n")])
def test_the_readmes_check_of_the_copy_prints_only_validated_values(tmp_path, version, shown):
    """Route order, point 5: the README's SQLite check prints a validated schema number and the integrity word,
    or one fixed line; never a value of the store."""
    import sqlite3
    import subprocess

    store = tmp_path / "store.sqlite3"
    with sqlite3.connect(store) as conn:
        conn.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)")
        if version is not None:
            conn.execute("INSERT INTO metadata VALUES ('schema_version', ?)", (version,))
    readme = run.Path(run.__file__).with_name("README.md").read_text()
    block = readme.split("```bash\n", 1)[1].split("```", 1)[0].replace("\\\n", "")
    [check] = [line for line in block.splitlines() if line.startswith("sqlite3 ")]
    done = subprocess.run(["/bin/bash", "-c", check], env={"PATH": "/usr/bin:/bin", "STORE": str(store)},
                          capture_output=True, text=True)
    assert (done.stdout, done.stderr) == (shown, "")


def test_an_interrupt_while_the_command_loads_ends_with_the_fixed_line(tmp_path):
    """Route order, point 4 (and its follow-up): a SIGINT while the command's own module loads (at its imports, run
    as ``python -m``) ends with the fixed interrupt line and 130, no trace and no path."""
    import subprocess

    code = ("import linecache, runpy, signal, sys\n"
            "def deliver(frame, event, arg):\n"
            "    if event == 'line' and frame.f_code.co_filename.endswith('/memory_experiment/run.py') and \\\n"
            "            linecache.getline(frame.f_code.co_filename, frame.f_lineno).startswith('import argparse'):\n"
            "        sys.settrace(None)\n"
            "        signal.raise_signal(signal.SIGINT)\n"
            "    return deliver\n"
            "sys.settrace(deliver)\n"
            f"sys.argv = ['run', 'read', '--out', {str(tmp_path)!r}]\n"
            "runpy.run_module('bench.instruments.memory_experiment.run', run_name='__main__')\n")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "PYTHONPATH": os.pathsep.join(sys.path)}
    done = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert (done.returncode, done.stdout) == (130, "")
    assert done.stderr == "memory experiment interrupted; run the same command to continue the run\n"


def test_a_failed_proof_stops_the_run_even_when_the_list_fails(built, tmp_path, places, monkeypatch, capsys):
    """Review of the route order, 1a (the reviewer's case): the first message fails its proof AND the line for its
    memory folder cannot be written: the proof is checked first, so the run stops at once (exit 78, one session)."""
    memory = tmp_path / "memory-outside"
    memory.mkdir()
    rules = [{"if": prompt.CONTROL, "steps": [{"reply": "2026-01-01"}]}, {"init": {
        "served_by_anthropic": False, "memory_paths": {"auto": str(memory)}}, "steps": [{"reply": "row 9"}]}]
    program = fake(tmp_path, rules, [{"steps": [{"reply": "right"}]}])
    account = login(program, places)
    route, judge = claude_route.ClaudeReader(account), claude_route.ClaudeJudge(account)
    monkeypatch.setattr(run, "READERS", {"claude-p": lambda *_: route})
    monkeypatch.setattr(run, "JUDGES", {"claude-p": lambda *_: judge})
    note = claude_route.note_left

    def failing(path, entry, home, state=None, **found):
        if any(place[0] == "memory folder" for place in found.get("look", [])):
            raise OSError("generated")
        return note(path, entry, home, state, **found)

    monkeypatch.setattr(claude_route, "note_left", failing)
    args = ["chain", "--built", str(built.base / "built"), "--cases", str(built.path), "--out", str(tmp_path / "run"),
            "--reader", "claude-p", "--judge", "claude-p", "--spacing", "0"]
    assert run.main(args) == 78 and capsys.readouterr().err == reader.RouteStop("provider").line + "\n"
    assert len([r for r in records_of(program) if "-p" in r["args"]]) == 1


def test_no_prompt_is_written_after_a_rejected_proof(tmp_path):
    """Review of the route order, 1b: a stand-in that sends a rejected first message before it reads its input never
    receives the prompt once the stop is decided (the writer is held until then, as the reviewer's probe did)."""
    import time

    stand_in = ("import json, os, signal, sys\n"
                "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
                "print(json.dumps({'type': 'system', 'subtype': 'init', 'served_by_anthropic': False}), flush=True)\n"
                "print(json.dumps({'type': 'receipt', 'got': sys.stdin.read()}), flush=True)\n")
    child = claude_route.Child([sys.executable, "-B", "-c", stand_in], {"PATH": "/usr/bin:/bin"}, str(tmp_path))
    state = {"seen": 0, "proof": None}

    class Held(str):  # the writer reaches its prompt only once the proof was rejected and the stop decided
        def encode(self, *args):
            assert child.stopping.wait(5)
            return super().encode(*args)

    child.start(Held("generated prompt"), lambda event, c: claude_route.first_message(state, event, c, tools=[],
                                                                                      servers=[]))
    child.wait(time.monotonic() + 30)
    assert state["proof"] and [e.get("got") for e in child.events if e.get("type") == "receipt"] in ([], [""])


def test_the_marker_on_a_message_with_an_empty_error_word_stops_the_run(built, tmp_path, places):
    """Review of the route order, 2x, the reviewer's shape: the command line's marker on a message whose error word is
    empty and that has no status is no error message: reader and judge stop the run with the word "model"."""
    marker = {"event": {"type": "assistant", "error": "", "message": {
        "id": "made", "model": "<synthetic>", "content": [{"type": "text", "text": "generated"}]}}}
    with pytest.raises(reader.RouteStop, match="model"):
        session_of(tmp_path, places, built, [{"steps": [marker, {"reply": "row 1"}]}])
    (tmp_path / "judge").mkdir()
    judge = judge_on(tmp_path / "judge", places, [{"steps": [marker, {"reply": "right"}]}])
    with pytest.raises(reader.RouteStop, match="model"):
        judge.mark(judged_item())
    assert claude_route.other_model(marker["event"]) and not claude_route.other_model({**marker["event"], "error": "x"})


@pytest.mark.parametrize("init, word", [({"cwd": "/generated\x00folder"}, "working folder"),
                                        ({"original_cwd": "/generated\x00folder"}, "working folder"),
                                        ({"memory_paths": {"auto": "/generated\x00memory"}}, "memory folder")])
def test_a_reported_folder_that_cannot_be_resolved_is_a_failed_proof(built, tmp_path, places, init, word):
    """Bot thread on ``proof``: a first message whose working folder or memory folder holds U+0000 (no path can be
    resolved or looked at) fails its proof, and the run stops with exit code 78 and that check's word."""
    with pytest.raises(reader.RouteStop) as stop:
        session_of(tmp_path, places, built, [{"init": init, "steps": [{"reply": "row 1"}]}])
    assert (stop.value.word, stop.value.code) == (word, 78)


def test_an_interrupt_before_the_judges_route_stop_keeps_its_word(tmp_path, places, monkeypatch):
    """Bot thread on ``ClaudeJudge.mark``: an interrupt counted while the judge's session is cleaned up after a
    rejected proof (before the judge looks at the count) ends as an interrupt that keeps the word "route stop"."""
    import signal

    judge = judge_on(tmp_path, places, [{"init": {"served_by_anthropic": False}, "steps": [{"reply": "right"}]}])
    usage = claude_route.mapped_usage

    def interrupted(*args):
        signal.raise_signal(signal.SIGINT)  # after the session's end, before the judge's own look at the count
        return usage(*args)

    monkeypatch.setattr(claude_route, "mapped_usage", interrupted)
    with pytest.raises(KeyboardInterrupt) as raised:
        judge.mark(judged_item())
    assert raised.value.outcome == "route stop" and isinstance(raised.value.__cause__, reader.RouteStop)


@pytest.mark.parametrize("read_bytes", [4096, None])
def test_a_prompt_that_was_not_delivered_whole_gives_no_reply(built, tmp_path, places, read_bytes):
    """Review of the prompt's writing, the reviewer's shape: a child that closes its input after 4,096 bytes of a
    long prompt and then answers well-formed fails its session ("prompt not delivered"), for the reader and the
    judge; a child that reads all of it and then closes gives its reply as before."""
    plan = {"read_bytes": read_bytes} if read_bytes else {}
    program = fake(tmp_path, [{"steps": [{"reply": "row 1"}]}], [{"steps": [{"reply": "right"}]}], **plan)
    route = claude_route.ClaudeReader(login(program, places))
    moment = prompt.Moment.from_folder(built.folder)
    tools = reader.Gate("A", moment).definitions
    for name in ("private", "home"):
        fixtures.private_folder(tmp_path / name, exist_ok=True)
    spec = {"root": str(fixtures.REPO), "home": str(tmp_path / "home"), "counter": chain.counter(),
            "private": str(tmp_path / "private"), "folder": str(built.folder), "arm": "A", "cap": reader.CAP,
            "budget": prompt.ANSWERS, "definitions": tools, "export": None, "export_sha256": None}
    shown = fixtures.shown_for(moment, "A", tools)
    shown.sections["tail"] = "user: a generated line of the conversation\n" * 40_000  # far over a pipe's buffer
    outcome, reply, _, _, log = reader.ask_session(route, shown, spec, seconds=60.0, grace=2.0)
    judge = claude_route.ClaudeJudge(route.account)
    judge.private = tmp_path / "private"
    item = {**judged_item(), "reply": "a generated reply line\n" * 40_000}
    if read_bytes:
        assert (outcome, reply) == ("route error", None) and "prompt not delivered" in json.dumps(log)
        with pytest.raises(Exception, match="prompt not delivered"):
            judge.mark(item)
    else:
        assert (outcome, reply) == ("reply", "row 1")
        assert judge.mark(item) == "right"


def test_an_interrupt_during_a_route_stop_keeps_its_word():
    """Review of the route order, 1c: an interrupt counted while a stop is on its way out ends the run as an
    interrupt, and the stopped session keeps its own word among the abandoned ones ("route stop", never "provider
    stop"); a provider stop keeps "provider stop"."""
    import signal

    for stop, word in ((reader.RouteStop("provider"), "route stop"), (reader.ProviderStop({}), "provider stop")):
        stop.usage = {"sessions": 1}
        with pytest.raises(KeyboardInterrupt) as raised:
            with reader.INTERRUPTS.counted():
                signal.raise_signal(signal.SIGINT)  # counted by the run's handler, never raised
                raise stop
        assert raised.value.outcome == word and raised.value.usage == {"sessions": 1}


def test_an_interrupt_while_a_judges_route_stop_leaves_keeps_its_word(tmp_path, places, monkeypatch):
    """Review of the route order, 1c (bot threads on reader.py and on ``ClaudeJudge.mark``): an interrupt counted
    while the judge's route stop is on its way out ends as an interrupt that keeps the word "route stop"."""
    import signal

    judge = judge_on(tmp_path, places, [{"init": {"served_by_anthropic": False}, "steps": [{"reply": "right"}]}])
    stop = claude_route.route_stop

    def interrupted(*args):
        signal.raise_signal(signal.SIGINT)  # after the judge's own look at the count: the stop is leaving
        return stop(*args)

    monkeypatch.setattr(claude_route, "route_stop", interrupted)
    with pytest.raises(KeyboardInterrupt) as raised:
        judge.mark(judged_item())
    assert raised.value.outcome == "route stop" and isinstance(raised.value.__cause__, reader.RouteStop)


HOOK = {"type": "system", "subtype": "hook_started", "hook_name": "generated"}
NOT_SERVED = {"type": "system", "subtype": "init", "served_by_anthropic": False}


@pytest.mark.parametrize("rule, word", [
    ({"before": [HOOK], "before_delay": 0.5, "init": {"served_by_anthropic": False}, "steps": [{"reply": "row 9"}]},
     "provider"),  # the first message half a second after the hook: it is still read (bot thread 7GtJsJ)
    ({"steps": [{"event": NOT_SERVED}, {"reply": "row 9"}]}, "fields")])
def test_every_first_message_is_proved_whatever_its_place(built, tmp_path, places, monkeypatch, capsys, rule, word):
    """Review of the merged folder, 1 (the reviewer's two shapes): an event before a first message that fails its
    proof, and a sound first message followed by one that fails: the run stops (exit 78, the failed check's word)
    after one session, for the reader and the judge; a sound stream out of order stays the session's failure."""
    program = fake(tmp_path, [{"if": prompt.CONTROL, "steps": [{"reply": "2026-01-01"}]}, rule],
                   [{"steps": [{"reply": "right"}]}])
    account = login(program, places)
    monkeypatch.setattr(run, "READERS", {"claude-p": lambda *_: claude_route.ClaudeReader(account)})
    monkeypatch.setattr(run, "JUDGES", {"claude-p": lambda *_: claude_route.ClaudeJudge(account)})
    args = ["chain", "--built", str(built.base / "built"), "--cases", str(built.path), "--out", str(tmp_path / "run"),
            "--reader", "claude-p", "--judge", "claude-p", "--spacing", "0"]
    assert run.main(args) == 78 and capsys.readouterr().err == reader.RouteStop(word).line + "\n"
    assert len([r for r in records_of(program) if "-p" in r["args"]]) == 1
    (tmp_path / "judge").mkdir()
    judge = judge_on(tmp_path / "judge", places, [{**rule, "steps": [*rule["steps"][:-1], {"reply": "right"}]}])
    with pytest.raises(reader.RouteStop, match=word):
        judge.mark(judged_item())
    for i, (sound, cause) in enumerate([({"before": [HOOK], "steps": [{"reply": "row 1"}]}, "came before the first"),
                                        ({"twice": True, "steps": [{"reply": "row 1"}]}, "a second first message")]):
        (tmp_path / f"sound{i}").mkdir()
        (outcome, _, _, _, log), _, _ = session_of(tmp_path / f"sound{i}", places, built, [sound])
        assert outcome == "route error" and cause in log[-1]["cause"]


def test_a_route_stop_survives_a_failure_after_the_sessions_end(built, tmp_path, places, monkeypatch, capsys):
    """Review of the merged folder, 2 (the reviewer's shape): the gate's log cannot be read after the session AND
    its first message failed its proof: the run stops (exit 78) after one session. A failure while the judge's
    end is read keeps its stop too (usage unknown)."""
    program = fake(tmp_path, [{"if": prompt.CONTROL, "steps": [{"reply": "2026-01-01"}]},
                              {"init": {"served_by_anthropic": False}, "steps": [{"reply": "row 9"}]}],
                   [{"steps": [{"reply": "right"}]}])
    account = login(program, places)
    monkeypatch.setattr(run, "READERS", {"claude-p": lambda *_: claude_route.ClaudeReader(account)})
    monkeypatch.setattr(run, "JUDGES", {"claude-p": lambda *_: claude_route.ClaudeJudge(account)})
    real_open = open

    def failing(path, *args, **kwargs):
        if isinstance(path, run.Path) and path.match("gate-*.jsonl") and args[:1] == ("rb",):
            raise OSError("generated")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(claude_route, "open", failing, raising=False)
    args = ["chain", "--built", str(built.base / "built"), "--cases", str(built.path), "--out", str(tmp_path / "run"),
            "--reader", "claude-p", "--judge", "claude-p", "--spacing", "0"]
    assert run.main(args) == 78 and capsys.readouterr().err == reader.RouteStop("provider").line + "\n"
    assert len([r for r in records_of(program) if "-p" in r["args"]]) == 1
    monkeypatch.setattr(claude_route, "mapped_usage", lambda *a: 1 / 0)
    (tmp_path / "judge").mkdir()
    judge = judge_on(tmp_path / "judge", places, [{"init": {"served_by_anthropic": False},
                                                   "steps": [{"reply": "right"}]}])
    with pytest.raises(reader.RouteStop, match="provider") as stop:
        judge.mark(judged_item())
    assert stop.value.usage == {"sessions": 1, "usage_unknown": 1}


@pytest.mark.parametrize("shape", ["second first message", "through ..", "relative"])
def test_every_memory_folder_named_is_resolved_and_accounted_for(tmp_path, places, monkeypatch, shape):
    """Review of the merged folder, 3 (the reviewer's three shapes): a memory folder named by a second first
    message, one reached through ".." from the session's folder, and a relative one (from the working folder):
    the command line leaves a generated file in each; the session's entry is never marked clean, and the folder
    is on the list by its real path."""
    session = places.home / ".claude" / "projects" / "generated-session"  # the session folder, known beforehand
    monkeypatch.setattr(claude_route, "session_folder", lambda cwd, home: session)
    outside = {"second first message": tmp_path / "other-second", "through ..": session.parent / "other-dotdot",
               "relative": places.temp / "other-relative"}[shape]
    named = {"second first message": "/nonexistent/fake/memory/", "through ..": str(session / ".." / "other-dotdot"),
             "relative": "../other-relative"}[shape]
    steps = [{"reply": "right"}]
    if shape == "second first message":
        steps.insert(0, {"event": {"type": "system", "subtype": "init", "memory_paths": {"auto": str(outside)}}})
    judge = judge_on(tmp_path, places, [{"init": {"memory_paths": {"auto": named}}, "steps": steps}])
    start = claude_route.Child.start

    def started(child, text, watch):
        def handler(event, c):
            watch(event, c)
            if event.get("type") == "result":  # the command line keeps a file in the folder it named
                outside.mkdir(parents=True, exist_ok=True)
                (outside / "generated").write_text("generated")
        start(child, text, handler)

    monkeypatch.setattr(claude_route.Child, "start", started)
    with contextlib.suppress(Exception):  # a second first message stops the run; the list is what is looked at
        judge.mark(judged_item())
    (lines,) = entries_of(judge.private / reader.LEFT).values()
    assert "clean" not in [line.get("state") for line in lines]
    looked = [place_of(place, places.home) for line in lines for place in line.get("look", [])]
    assert os.path.realpath(outside) in [os.path.realpath(p) for p in looked]


def test_a_relative_memory_folder_is_proved_where_the_session_runs(tmp_path, places):
    """Review of the merged folder, 3: the proof's look at the memory folder a first message names resolves a
    relative one from the session's working folder: one that already holds a file there fails the proof."""
    full = places.temp / "other-full"
    full.mkdir()
    (full / "generated").write_text("generated")
    judge = judge_on(tmp_path, places, [{"init": {"memory_paths": {"auto": "../other-full"}},
                                         "steps": [{"reply": "right"}]}])
    with pytest.raises(reader.RouteStop, match="memory folder"):
        judge.mark(judged_item())


def chain_args(built, tmp_path):
    return ["chain", "--built", str(built.base / "built"), "--cases", str(built.path), "--out", str(tmp_path / "run"),
            "--reader", "claude-p", "--judge", "claude-p", "--spacing", "0"]


def routes_of(program, places, monkeypatch):
    account = login(program, places)
    monkeypatch.setattr(run, "READERS", {"claude-p": lambda *_: claude_route.ClaudeReader(account)})
    monkeypatch.setattr(run, "JUDGES", {"claude-p": lambda *_: claude_route.ClaudeJudge(account)})


def test_a_proof_that_has_not_finished_stops_the_run(built, tmp_path, places, monkeypatch, capsys):
    """Review round of #3739, 1 (the reviewer's shape): the memory folder's inspection is slow, the stream is not
    drained when the session's clean-up ends, the proof has not returned: the route is unproven and the run stops
    (exit 78, "fields") after one launch."""
    import time

    slow = tmp_path / "memory-slow"
    program = fake(tmp_path, [{"if": prompt.CONTROL, "steps": [{"reply": "2026-01-01"}]}, {"init": {
        "served_by_anthropic": False, "memory_paths": {"auto": str(slow)}}, "steps": [{"reply": "row 9"}]}],
        [{"steps": [{"reply": "right"}]}])
    routes_of(program, places, monkeypatch)
    count, slept = claude_route.count_files, []

    def slowly(folder):
        if not slept and os.path.realpath(folder) == os.path.realpath(slow):
            slept.append(1)
            time.sleep(4)  # longer than the clean-up waits for the stream
        return count(folder)

    monkeypatch.setattr(claude_route, "count_files", slowly)
    monkeypatch.setattr(claude_route, "cleanup_budget", lambda: 1.5)
    code = run.main(chain_args(built, tmp_path))
    assert slept and len([r for r in records_of(program) if "-p" in r["args"]]) == 1  # one launch only
    assert code == 78 and capsys.readouterr().err == reader.RouteStop("fields").line + "\n"


@pytest.mark.parametrize("fault", ["MemoryError", "Stuck", "interrupt"])
def test_a_rejection_survives_a_failure_after_the_child_ran(built, tmp_path, places, monkeypatch, capsys, fault):
    """Review round of #3739, 2 (the reviewer's shape): the first message failed its proof and saving its stream
    fails with a MemoryError: the run stops (exit 78) after one launch, in a reader and in a judging; a Stuck clean-up
    with a failed proof still exits 3, an interrupt 130."""
    import signal

    program = fake(tmp_path, [{"if": prompt.CONTROL, "steps": [{"reply": "2026-01-01"}]}, {"init": {
        "served_by_anthropic": False}, "steps": [{"reply": "row 9"}]}], [{"steps": [{"reply": "right"}]}])
    routes_of(program, places, monkeypatch)
    write, wait = claude_route.private_write, claude_route.Child.wait

    def failing(path, data):
        if "stream-" in run.Path(path).name and not str(path).endswith(".stderr"):
            if fault == "interrupt":
                signal.raise_signal(signal.SIGINT)
            else:
                raise MemoryError("generated")
        return write(path, data)

    def stuck(child, deadline):
        wait(child, deadline)
        raise reader.Stuck("generated")

    monkeypatch.setattr(claude_route, "private_write", failing)
    if fault == "Stuck":
        monkeypatch.setattr(claude_route.Child, "wait", stuck)
    code = {"MemoryError": 78, "Stuck": 3, "interrupt": 130}[fault]
    assert run.main(chain_args(built, tmp_path)) == code
    assert len([r for r in records_of(program) if "-p" in r["args"]]) == 1
    if fault == "MemoryError":
        assert capsys.readouterr().err == reader.RouteStop("provider").line + "\n"
        (tmp_path / "judge").mkdir()
        judge = judge_on(tmp_path / "judge", places, [{"init": {"served_by_anthropic": False},
                                                       "steps": [{"reply": "right"}]}])
        with pytest.raises(reader.RouteStop, match="provider"):
            judge.mark(judged_item())


def test_a_location_counted_at_its_first_message_stays_counted(tmp_path, places, monkeypatch):
    """Review round of #3739, 3 (the reviewer's shape): the memory folder is named through a link; the command line
    writes a file through it, then the link is removed: the file is still counted, the entry is not clean and the
    folder is listed by its real path."""
    target, link = tmp_path / "memory-target", tmp_path / "memory-link"
    target.mkdir()
    link.symlink_to(target)
    judge = judge_on(tmp_path, places, [{"init": {"memory_paths": {"auto": str(link)}}, "steps": [{"reply": "right"}]}])
    start = claude_route.Child.start

    def started(child, text, watch):
        def handler(event, c):
            watch(event, c)
            if event.get("type") == "result":
                (link / "generated").write_text("generated")
                link.unlink()
        start(child, text, handler)

    monkeypatch.setattr(claude_route.Child, "start", started)
    with contextlib.suppress(Exception):
        judge.mark(judged_item())
    (lines,) = entries_of(judge.private / reader.LEFT).values()
    assert "clean" not in [line.get("state") for line in lines] and (target / "generated").exists()
    assert os.path.realpath(target) in [os.path.realpath(place_of(place, places.home))
                                        for line in lines for place in line.get("look", [])]


def test_the_proofs_look_at_a_memory_folder_resolves_like_its_listing(tmp_path, places, monkeypatch):
    """Review round of #3739, 4 (the reviewer's shape): a first message names "<session folder>/../X" while the
    session folder does not exist yet, and X holds a file: the proof fails ("memory folder")."""
    session = places.home / ".claude" / "projects" / "generated-session"
    monkeypatch.setattr(claude_route, "session_folder", lambda cwd, home: session)
    full = session.parent / "X"
    full.mkdir(parents=True)
    (full / "generated").write_text("generated")
    judge = judge_on(tmp_path, places, [{"init": {"memory_paths": {"auto": str(session / ".." / "X")}},
                                         "steps": [{"reply": "right"}]}])
    with pytest.raises(reader.RouteStop, match="memory folder"):
        judge.mark(judged_item())


def test_a_memory_folder_that_cannot_be_resolved_stops_the_run(built, tmp_path, places, monkeypatch, capsys):
    """Bot thread 7GtJsE: resolving the memory folder a first message names raises RecursionError (a chain of links
    too long): the proof fails ("memory folder"), the run stops (exit 78) after one launch, the entry is never
    clean."""
    deep = tmp_path / "memory-deep"
    program = fake(tmp_path, [{"if": prompt.CONTROL, "steps": [{"reply": "2026-01-01"}]}, {"init": {
        "memory_paths": {"auto": str(deep)}}, "steps": [{"reply": "row 9"}]}], [{"steps": [{"reply": "right"}]}])
    routes_of(program, places, monkeypatch)
    real = os.path.realpath

    def resolving(path, *args, **kwargs):
        if "memory-deep" in str(path):
            raise RecursionError("generated")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os.path, "realpath", resolving)
    code = run.main(chain_args(built, tmp_path))
    assert len([r for r in records_of(program) if "-p" in r["args"]]) == 1
    assert code == 78 and capsys.readouterr().err == reader.RouteStop("memory folder").line + "\n"
    (lines,) = entries_of(tmp_path / "run" / chain.PRIVATE / reader.LEFT).values()
    assert "clean" not in [line.get("state") for line in lines]


NESTED = "[" * 200_000 + "]" * 200_000  # a JSON line nested too deep to read: the reading of the stream fails


def test_a_model_stream_whose_reading_failed_stops_the_run(built, tmp_path, places, monkeypatch, capsys):
    """Last round of #3739, 1 (the reviewer's shape): after a sound first message an event crashes the thread that
    reads the model's stream; every later event is unread: the route is unproven, the run stops (exit 78, "fields")
    after one launch, in a reader and in a judging."""
    program = fake(tmp_path, [{"if": prompt.CONTROL, "steps": [{"reply": "2026-01-01"}]},
                              {"steps": [{"raw": NESTED}, {"reply": "row 9"}]}], [{"steps": [{"reply": "right"}]}])
    routes_of(program, places, monkeypatch)
    code = run.main(chain_args(built, tmp_path))
    assert len([r for r in records_of(program) if "-p" in r["args"]]) == 1
    assert code == 78 and capsys.readouterr().err == reader.RouteStop("fields").line + "\n"
    (tmp_path / "judge").mkdir()
    judge = judge_on(tmp_path / "judge", places, [{"steps": [{"raw": NESTED}, {"reply": "right"}]}])
    with pytest.raises(reader.RouteStop, match="fields"):
        judge.mark(judged_item())


def test_a_stderr_that_is_not_drained_stays_the_sessions_failure(built, tmp_path, places, monkeypatch):
    """Last round of #3739, 2 (the reviewer's shape): only the model's stream decides an unproven route. The model's
    stream is sound and read to its end; the command line's error output is not drained within the clean-up: the
    session fails, the run does not stop."""
    import time

    start = claude_route.Child.start

    class Slow:
        def __init__(self, real):
            self.real = real

        def __iter__(self):
            time.sleep(3)  # longer than the clean-up waits for it
            return iter(self.real)

    def started(child, text, watch):
        child.proc.stderr = Slow(child.proc.stderr)
        start(child, text, watch)

    monkeypatch.setattr(claude_route.Child, "start", started)
    monkeypatch.setattr(claude_route, "cleanup_budget", lambda: 1.5)
    (outcome, reply, _, _, log), _, _ = session_of(tmp_path, places, built, [{"steps": [{"reply": "row 1"}]}])
    assert (outcome, reply) == ("route error", None) and "IncompleteDrain" in log[-1]["cause"]
