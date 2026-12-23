"""Second-round scorer and live-command boundary regressions, with no model calls."""
import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.instruments.history_card.rollup_card import run, score
from bench.instruments.history_card.rollup_card.tests.test_card import Prepared, mini, product  # noqa: F401


@pytest.mark.parametrize("kind,start,text,want", [
    ("week", "2026-11-16", "| Date | Subject | Value |\n|---|---|---|\n| 2026-11-16 | review checklist 12345 | Varnholt-1 |\n| 2026-11-17 | archive index 22345 | Varnholt-2 |\n| 2026-11-18 | export queue 32345 | Varnholt-3 |", [(16, 16), (17, 17), (18, 18)]),
    ("week", "2026-11-16", "| Subject | Value | Date |\n|---|---|---|\n| review checklist 12345 | Varnholt-1 | 2026-11-16 |\n| archive index 22345 | Varnholt-2 | 2026-11-17 |", [(16, 16), (17, 17)]),
    ("week", "2026-11-16", "2026-11-16: review checklist 12345 assignment set to Varnholt-1\n2026-11-17: archive index 22345 assignment set to Varnholt-2\n2026-11-18: export queue 32345 event Varnholt-3", [(16, 16), (17, 17), (18, 18)]),
    ("week", "2026-11-16", "**2026-11-16** — review checklist 12345: Varnholt-1  \n**2026-11-17** — archive index 22345: Varnholt-2", [(16, 16), (17, 17)]),
    ("week", "2026-11-16", "## Project notes, 2026-11-16 to 2026-11-20\n- review checklist 12345: Varnholt-1\n- archive index 22345: Varnholt-2", [None, None]),
    ("month", "2026-12-01", "# Project summary: December 1–4, 2026\n- review checklist 12345: Varnholt-1", [None]),
    ("day", "2026-11-17", "Messages: 2026-11-16T14:00:00+00:00 to 2026-11-17T00:20:00+00:00\n\n- archive index 22345: Varnholt-1", [(17, 17)]),
    ("week", "2026-11-16", "### 2026-11-16 — Assignments\n- Varnholt-1 for review checklist 12345\n\n### 2026-11-17 — Assignments, recorded events and open layout questions\n- Varnholt-2 for archive index 22345", [(16, 16), (17, 17)]),
    ("week", "2026-11-16", "### 2026-11-16\n- Varnholt-1\n\n### 2026-11-20\n- Varnholt-2\n\n## Still open at the end of the week\n- Varnholt-3 needs a review", [(16, 16), (20, 20), None]),
    ("week", "2026-11-16", "- **November 16 – 2 assignments:** Varnholt-1 and Varnholt-2", [(16, 16), (16, 16)]),
    ("week", "2026-11-16", "- From 2026-11-16 through 2026-11-19 the reference was Varnholt-1.", [(16, 19)]),
    ("week", "2026-11-16", "- Between 16 and 18 November the entry was Varnholt-1.", [(16, 18)]),
    ("day", "2026-11-17", "## 2026-11-17\n### Late-night messages (2026-11-16)\n- Varnholt-1\n### Main discussion\n- Varnholt-2", [(16, 16), (17, 17)]),
    ("week", "2026-11-16", "- 2026-11-16/17: Varnholt-1 discussed.", [(16, 17)]),
    ("week", "2026-11-16", "## 2026-11-16\n### Related assignments\n- Varnholt-1\n## Pending\n- Varnholt-2", [(16, 16), None]),
    ("week", "2026-11-16", "Week of 2026-11-16\n- Varnholt-1\n## Week starting 16 November\n- Varnholt-2", [None, None]),
    ("week", "2026-11-16", "## Week starting 16 November Varnholt-1\n- Varnholt-2", [None, None]),
    ("day", "2026-11-17", "## Project notes 2026-11-15 to 2026-11-16\n- Varnholt-1", [(17, 17)]),
    ("week", "2026-11-16", "- From November 16 to November 22, Varnholt-1 held.", [None]),
    ("month", "2026-11-01", "- November 1 to November 30: Varnholt-1.", [None]),
    ("week", "2026-11-16", "- November 16–2: Varnholt-1.", [(16, 16)]),
    ("week", "2026-11-16", "## 2026-11-16 Varnholt-1\n- Varnholt-2", [(16, 16), None]),
    ("week", "2026-11-16", "## 2026-11-16 to 2026-11-18 Varnholt-1\n- Varnholt-2", [None, None]),
    ("day", "2026-11-17", "- 2026-11-17T08:00 to 2026-11-17T17:40: a set to Varnholt-1", [(17, 17)]),
    ("day", "2026-11-18", "- 2026-11-17T08:00 to 2026-11-17T17:40: a set to Varnholt-1", [(18, 18)]),
    ("day", "2026-11-18", "- 2026-11-17T08:00 to 2026-11-17T17:40: tomorrow Varnholt-1", [(19, 19)]),
    ("day", "2026-11-18", "- 2026-11-17T08:00 to 2026-11-17T17:40: Friday Varnholt-1", [(20, 20)]),
    ("day", "2026-11-18", "## 2026-11-16\n- 2026-11-17T08:00 to 2026-11-17T17:40: Varnholt-1", [(16, 16)]),
    ("day", "2026-11-18", "- 2026-11-17T08:00 to 2026-11-17: Varnholt-1", [(17, 17)]),
    ("day", "2026-11-18", "- 2026-11-17T08:00 to 2026-11-17T17:40: Varnholt-1 on 2026-11-16", [(16, 16)]),
    ("week", "2026-11-16", "- 2026-11-17T08:00 to 2026-11-17T17:40: Varnholt-1", [(17, 17)]),
    ("week", "2026-11-16", "## 2026-11-16\n- Varnholt-1\n**2026-11-17 — Assignments, recorded events and open layout questions**\n- Varnholt-2\n**More open layout questions**\n- Varnholt-3", [(16, 16), (17, 17), (17, 17)]),
    ("week", "2026-11-16", "**2026-11-17 — Assignments, recorded events and open layout questions**:\n- Varnholt-1", [(17, 17)]),
    ("week", "2026-11-16", "**2026-11-17 — Assignments, recorded events and open layout questions:**\n- Varnholt-1", [(17, 17)]),
    ("week", "2026-11-16", "## 2026-11-16\n**2026-11-17 — Assignments, recorded events and Varnholt-1**\n- Varnholt-2", [(17, 17), (16, 16)]),
    ("week", "2026-11-16", "- November 17–19 during the review: Varnholt-1", [(17, 19)]),
    ("week", "2026-11-16", "- November 16 – 16 assignments: Varnholt-1", [(16, 16)]),
    ("week", "2026-11-16", "- November 16 – 42 assignments: Varnholt-1", [(16, 16)]),
])
def test_review_dates(kind, start, text, want):
    values = [f"Varnholt-{n}" for n in range(1, len(want) + 1)]
    expected = {(value, tuple(date(2026, 11, n) for n in days) if days else None) for value, days in zip(values, want)}
    assert score.dated_values(text, values, kind, start) == expected


def test_outside_and_missing():
    text = "2026-11-14 through 2026-12-08; 2026-11-15; 2026-12-07; 2026-11-16 to 2026-10-25"
    assert [row["date"][0] for row in score.outside_dates(text, "2026-11-16")] == ["2026-11-14", "2026-12-08", "2026-10-25"]
    manifest = mini(1)
    measured = score.measure(manifest, dict(rollups=[], answers={}, attempts=0))
    assert not measured["kept"] and not measured["present"]
    assert len(measured["missing"]) == measured["expected"]


def test_short_month_ranges():
    text = "November 16 – 2 assignments; November 17–19 during the review"
    assert not list(score.outside_dates(text, "2026-11-16"))
    assert score.dated_values("Varnholt-1 held November 29 to 2 December", ["Varnholt-1"], "week", "2026-11-23") == {
        ("Varnholt-1", (date(2026, 11, 29), date(2026, 12, 2)))}
    assert score.dated_values("Varnholt-1 held November 16–16, 2025", ["Varnholt-1"], "week", "2026-11-16") == {
        ("Varnholt-1", (date(2025, 11, 16), date(2025, 11, 16)))}


def test_style_scores():
    manifest = mini(1)
    styles = (
        lambda d, s, v: f"- {s}: {v} ({d})",
        lambda d, s, v: f"| {d} | {s} | {v} |",
        lambda d, s, v: f"| {s} | {v} | {d} |",
        lambda d, s, v: f"{d}: {s} is {v}",
        lambda d, s, v: f"- {d}: {s} -> {v}",
    )
    def measure(style):
        text = "\n".join(style(f["true"], f["subject"], f["value"]) for f in manifest["facts"])
        rows = [dict(kind=kind, start=start, ready=True, reason="", text=text)
                for kind, starts in manifest["expected"].items() for start in starts]
        res = score.measure(manifest, dict(rollups=rows, answers={}, attempts=0))
        return res["false"], res["kept"], res["present"]
    baseline = measure(styles[0])
    for style in styles[1:]:
        assert measure(style) == baseline


@pytest.fixture
def fake_codex(tmp_path, monkeypatch):
    home = tmp_path / "codex-home"
    home.mkdir()
    log = tmp_path / "calls.jsonl"
    script = tmp_path / "codex"
    script.write_text(f"#!{sys.executable}\n" + '''import hashlib, json, os, re, sys
from pathlib import Path
args = sys.argv[1:]
for key in ("include_environment_context", "include_permissions_instructions", "include_apps_instructions", "skills.include_instructions", "features.apps"):
    assert key + "=false" in args
    assert args[args.index(key + "=false") - 1] == "-c"
assert os.environ["CODEX_HOME"] == os.environ["FAKE_HOME"]
if args[:2] == ["debug", "prompt-input"]:
    for setting in ('model="gpt-6.1-sol"', 'model_reasoning_effort="low"'):
        assert setting in args and args[args.index(setting) - 1] == "-c"
    print(json.dumps([{"id": str(os.getpid()), "role": "developer", "content": [{"type": "input_text", "text": os.environ.get("FAKE_CONTEXT", "fixed prompt")}], "internal_chat_message_metadata_passthrough": {"create_time": os.getpid()}}]))
    sys.exit(0)
assert args[0] == "exec" and "--ignore-user-config" in args
prompt = sys.stdin.read()
log = Path(os.environ["FAKE_LOG"])
rows = log.read_text().splitlines() if log.exists() else []
with log.open("a") as out:
    out.write(json.dumps({"prompt_sha": hashlib.sha256(prompt.encode()).hexdigest()}) + "\\n")
mode = os.environ.get("FAKE_MODE", "ok")
print("model: " + ("wrong" if mode == "wrong_model" else "gpt-6.1-sol"), file=sys.stderr)
print("reasoning effort: " + ("high" if mode == "wrong_effort" else "low"), file=sys.stderr)
if mode in ("limit", "auth", "wrong_model", "wrong_effort"):
    print({"limit": "usage limit", "auth": "not logged in"}.get(mode, "bad pin"), file=sys.stderr)
    sys.exit(1)
if mode == "fail" or (mode == "twice" and len(rows) < 2):
    sys.exit(2)
ids = re.findall(r"^(q\\d+):", prompt, re.M)
Path(args[args.index("--output-last-message") + 1]).write_text(json.dumps(dict.fromkeys(ids, "none")) if ids else "prepared reply")
''')
    script.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("CODEX_HOME", str(home))
    monkeypatch.setenv("FAKE_HOME", str(home))
    monkeypatch.setenv("FAKE_LOG", str(log))
    return log


def test_prompt_input(fake_codex, tmp_path, monkeypatch):
    one = run.verify_context(tmp_path, tmp_path)
    two = tmp_path / "other"
    two.mkdir()
    assert run.verify_context(tmp_path, two) == one
    assert run.load(tmp_path / "prompt-input.json") == one
    for leak in ("current_date", '"timezone": "UTC"', "AGENTS.md instructions", date.today().strftime("%Y-%m-%d"),
                 "mcp__codex_apps__github"):
        monkeypatch.setenv("FAKE_CONTEXT", leak)
        with pytest.raises(run.StageStop, match="forbidden"):
            run.verify_context(tmp_path, two)
    monkeypatch.setenv("FAKE_CONTEXT", "changed but clean")
    with pytest.raises(run.StageStop, match="differs"):
        run.verify_context(tmp_path, two)
    monkeypatch.delenv("CODEX_HOME")
    with pytest.raises(run.StageStop, match="isolated"):
        run.prompt_input(two)
    monkeypatch.setenv("CODEX_HOME", str(Path.home() / ".codex"))
    with pytest.raises(run.StageStop, match="isolated"):
        run.prompt_input(two)


def test_prompt_input_home_config(fake_codex, tmp_path):
    config = Path(os.environ["CODEX_HOME"]) / "config.toml"
    fingerprint = run.prompt_input(tmp_path)
    config.write_text('cli_auth_credentials_store = "file"\n[shell_environment_policy]\ninherit = "none"\n')
    assert run.prompt_input(tmp_path) == fingerprint
    config.write_text('model = "fixture-value"\n[features]\nfixture = true\n')
    with pytest.raises(run.StageStop) as exc:
        run.prompt_input(tmp_path)
    assert str(exc.value) == "the Codex home has settings of its own: features, model"


@pytest.mark.parametrize("directory", [False, True])
def test_prompt_input_unreadable_home_config(fake_codex, tmp_path, directory):
    config = Path(os.environ["CODEX_HOME"]) / "config.toml"
    if directory:
        config.mkdir()
    else:
        config.write_text('model = "unterminated-fixture-value')
    with pytest.raises(run.StageStop, match="cannot read Codex home config.toml"):
        run.prompt_input(tmp_path)


@pytest.mark.usefixtures("product")
def test_summary_retry_and_pin(fake_codex, tmp_path, monkeypatch):
    ledger = run.Ledger(tmp_path / "attempts.json")
    monkeypatch.setenv("FAKE_MODE", "twice")
    from agent import auxiliary_client
    with run.live_model(tmp_path, ledger, {"stage": "summarise"}):
        def call():
            return auxiliary_client.call_llm(messages=[dict(role="user", content="fixed prompt")], timeout=600)
        assert call().choices[0].message.content == "prepared reply"
        assert [r["status"] for r in ledger.rows] == ["failed", "failed", "finished"]
        assert len({json.loads(row)["prompt_sha"] for row in fake_codex.read_text().splitlines()}) == 1
        for mode in ("limit", "auth", "wrong_model", "wrong_effort", "fail"):
            monkeypatch.setenv("FAKE_MODE", mode)
            before = ledger.total()
            with pytest.raises(run.StageStop):
                call()
            assert ledger.total() - before == (3 if mode == "fail" else 1)


def test_timeout_retry_and_cap(fake_codex, tmp_path):
    ledger = run.Ledger(tmp_path / "attempts.json")
    tried = []
    def original(cmd, **kwargs):
        tried.append(cmd)
        if len(tried) < 3:
            raise subprocess.TimeoutExpired(cmd, 600)
        return subprocess.CompletedProcess(cmd, 0, "", "model: gpt-6.1-sol\nreasoning effort: low\n")
    def call():
        return run.guarded_codex(original, ["codex", "exec"], timeout=600)
    assert ledger.call(call, context={"stage": "build"}).returncode == 0
    assert tried[0] == tried[1] == tried[2]
    assert [r["status"] for r in ledger.rows] == ["failed", "failed", "finished"]
    assert run.failed_attempts(ledger.rows)["build"] == 2
    assert run.call_times(ledger.rows)["build"]["max"] >= run.call_times(ledger.rows)["build"]["p95"]


@pytest.mark.parametrize("marker", ["429", "not logged in"])
@pytest.mark.parametrize("timeout", [False, True])
def test_echoed_prompt_is_retryable(fake_codex, tmp_path, marker, timeout):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text(f"Generated text with {marker} in it.\n")
    def call(error):
        def original(cmd, *, stdin):
            output = "model: gpt-6.1-sol\nreasoning effort: low\n" + stdin.read() + error
            if timeout:
                raise subprocess.TimeoutExpired(cmd, 600, stderr=output.encode())
            return subprocess.CompletedProcess(cmd, 1, "", output)
        with prompt.open() as stdin:
            return run.guarded_codex(original, ["codex", "exec"], stdin=stdin)
    with pytest.raises(run.RetryableCall):
        call("temporary failure")
    with pytest.raises(run.StageStop, match="usage limit or sign-in"):
        call(marker)


def test_unreadable_prompt_keeps_error_detection(fake_codex, tmp_path):
    def original(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, "", "429")
    with pytest.raises(run.StageStop, match="usage limit or sign-in"):
        run.guarded_codex(original, ["codex", "exec"])
    with pytest.raises(run.StageStop, match="usage limit or sign-in"):
        run.guarded_codex(original, ["codex", "exec"], stdin=SimpleNamespace(name=tmp_path / "missing.txt"))


@pytest.mark.usefixtures("product")
def test_build_retry_reader_and_timeout(fake_codex, tmp_path):
    class FlakyPrepared(Prepared):
        def call(self, *args):
            if not self.calls:
                self.calls += 1
                raise TimeoutError("one retry")
            return super().call(*args)
    manifest = mini(1)
    ledger = run.Ledger(tmp_path / "attempts.json")
    summary = run.summarise(manifest, tmp_path, ledger, dict(stage="summarise"), prepared=FlakyPrepared(manifest))
    original = tmp_path / summary["store"]
    began = ledger.total()
    built = run.build(manifest, original, tmp_path, ledger, dict(stage="build"), prepared=lambda arm: FlakyPrepared(manifest, arm))
    build_rows = ledger.rows[began:]
    assert build_rows[0]["arm"] == "on" and list(built) == ["on", "off"]
    assert len(build_rows) - sum(b["attempts"] for b in built.values()) == 2
    assert all(r["ready"] for b in built.values() for r in b["rollups"])
    assert all(row["call"]["timeout_s"] == 600 for row in ledger.rows)
    before = ledger.total()
    reads = run.read(manifest, {arm: tmp_path / b["store"] for arm, b in built.items()}, tmp_path, ledger, dict(stage="read"))
    assert all(set(r["answers"].values()) == {"none"} for r in reads.values())
    assert ledger.total() - before == len(fake_codex.read_text().splitlines())


def test_identities(tmp_path, monkeypatch):
    def git(*args):
        if args == ("rev-parse", "HEAD"):
            return "sha"
        assert args == ("status", "--porcelain", "--untracked-files=normal")
        return ""
    monkeypatch.setattr(run, "git", git)
    monkeypatch.setattr(run, "counter_identity", lambda: {"counter": "char_estimate", "state": "unavailable"})
    run.identity(tmp_path)
    receipt = run.load(tmp_path / "run.json")
    assert receipt["card_sha256"] == run.card_hash() and receipt["python"] == sys.version
    run.save(tmp_path / "pilot-score.json", dict(verdict="PASS", identity=receipt))
    run.require_pilot(tmp_path)
    for key in ("card_sha256", "python", "token_counter"):
        wrong = dict(receipt, **{key: "different"})
        run.save(tmp_path / "pilot-score.json", dict(verdict="PASS", identity=wrong))
        with pytest.raises(run.StageStop, match="same run identity"):
            run.require_pilot(tmp_path)
        run.save(tmp_path / "run.json", wrong)
        with pytest.raises(run.StageStop, match="identity changed"):
            run.identity(tmp_path)
        run.save(tmp_path / "run.json", receipt)


def test_product_requires_clean_checkout(monkeypatch):
    def load_engine(arm, *, allow_bench_edits=False):
        assert not allow_bench_edits
    monkeypatch.setattr(run.seam, "load_engine", load_engine)
    run.product("sha")


def test_identity_rejects_dirty_checkout(tmp_path, monkeypatch):
    def git(*args):
        if args == ("rev-parse", "HEAD"):
            return "sha"
        assert args == ("status", "--porcelain", "--untracked-files=normal")
        return " M bench/instruments/compaction_probe/track_s/s2/s2lib/seam.py"
    monkeypatch.setattr(run, "git", git)
    monkeypatch.setattr(run, "counter_identity", lambda: {"counter": "char_estimate", "state": "unavailable"})
    with pytest.raises(run.StageStop, match="dirty worktree"):
        run.identity(tmp_path)
    assert not (tmp_path / "run.json").exists()
