"""Dispatch regressions: generated stores and the fake command line only."""
import json
from types import SimpleNamespace

import pytest

from bench.instruments.memory_experiment import chain, claude_route, marks, prompt, reader, run
from bench.instruments.memory_experiment.tests import test_route as fixtures
from bench.instruments.memory_experiment.tests.test_route import fake, login, session_of, records_of

built = fixtures.built
places = fixtures.places
hermetic = fixtures.hermetic


@pytest.fixture(autouse=True)
def isolated_cli_home(monkeypatch, tmp_path):
    home = tmp_path / "cli-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home))


@pytest.mark.parametrize("mode", ["provider", "provider_status", "status_only", "terminal", "retry_ok", "retry_timeout",
                                  "retry_exit", "rejected_ok", "rejected_exit"])
@pytest.mark.parametrize("kind", ["reader", "judge"])
def test_provider_shapes(built, tmp_path, places, monkeypatch, mode, kind):
    monkeypatch.setattr(claude_route, "STOP_GRACE", (0.1, 0.1))
    rule = {"mode": mode, "steps": []}
    def call():
        if kind == "reader":
            return session_of(tmp_path, places, built, [rule], seconds=2)[0]
        judge = claude_route.ClaudeJudge(login(fake(tmp_path, judge_rules=[rule]), places))
        mark = judge.mark({"question": "q", "expected": "e", "stale": "", "reply": "r",
                           "marks": list(marks.MARKS)}, seconds=2)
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
                            bad_lines=int(fault == "bad_lines"), bad_bytes=int(fault == "bad_bytes"))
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
