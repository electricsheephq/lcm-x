import json
from types import SimpleNamespace

import pytest

from bench.instruments.quick_card import p2, report, run


def test_shadow_counts_and_renders_all_buckets(monkeypatch):
    known = ["both new", "engine known", "copy", "both known", "later"]
    messages = [{"role": "user", "content": name} for name in known]
    verdicts = [
        SimpleNamespace(verdict=verdict, reason=reason)
        for verdict, reason in [
            ("new", None), ("new", "window"), ("skip", "prefix"),
            ("replay", "prefix"), ("new", "deferred"),
        ]
    ]
    engine = SimpleNamespace(_conversation_id="C", _session_id="S")
    rows = {1: ("C", "S", p2.digest(messages[2]), None)}
    shadow = p2.Observation(True)
    monkeypatch.setattr(p2, "classify", lambda *_: verdicts)
    with shadow.observe(engine, rows.copy, messages, turn=1, phase="build-restart"):
        for index in (0, 2, 4):
            rows[len(rows) + 1] = ("C", "S", p2.digest(messages[index]), None)

    build = shadow
    shadow = p2.Observation(True)
    shadow.extend(json.loads(json.dumps(build.state())))

    def fail(*_):
        raise ValueError("x" * 140)

    monkeypatch.setattr(p2, "classify", fail)
    with shadow.observe(engine, rows.copy, messages, turn=2, phase="score"):
        rows[5] = ("C", "S", "turn still ran", None)
    card = shadow.result(shadow.checkpoints)
    counted = {
        "both_new": 1, "both_known": 1, "p2_known_engine_stored": 1, "p2_new_engine_known": 1, "deferred": 1,
        "error": 0, "unmatched_stored": 0,
    }
    assert card["turns"] == [
        {"turn": 1, "phase": "build-restart"} | counted,
        {"turn": 2, "phase": "score"} | dict.fromkeys(counted, 0) | {"error": 1},
    ]
    assert card["totals"] == counted | {"error": 1}
    assert card["verdicts"] == {"new": 3, "skip": 1, "replay": 1}
    assert card["reasons"] == {"unspecified": 1, "window": 1, "prefix": 2, "deferred": 1}
    assert card["errors"] == [{"turn": 2, "phase": "score", "type": "ValueError", "message": "x" * 120}]
    assert card["neutral"] is True
    assert "first_difference" not in card
    rendered = report.p2_table(card)
    for bucket, count in card["totals"].items():
        assert f"| `{bucket}` | {count} |" in rendered
    assert "P2 known, engine stored: build-restart turn 1 (1)." in rendered
    assert "Neutral against the no-P2 run: yes." in rendered

    baseline = shadow.checkpoints[:1] + [shadow.checkpoints[1] | {"row_keys": "different"}]
    changed = shadow.result(baseline)
    assert changed["neutral"] is False
    assert changed["first_difference"] == {"turn": 2, "phase": "score"}
    assert "First difference: score turn 2." in report.p2_table(changed)


def test_shadow_credits_newest_match_and_filters_stored_rows(monkeypatch):
    repeated = {"role": "user", "content": "repeated"}
    foreign = {"role": "user", "content": "stored outside this view's conversation or session"}
    messages = [repeated, foreign, repeated.copy()]
    verdicts = [SimpleNamespace(verdict=value, reason=None) for value in ("skip", "skip", "new")]
    monkeypatch.setattr(p2, "classify", lambda *_: verdicts)
    engine = SimpleNamespace(_conversation_id="C", _session_id="S")
    rows = {1: ("C", "S", p2.digest(repeated), None)}
    shadow = p2.Observation(True)

    with shadow.observe(engine, rows.copy, messages, turn=1, phase="score"):
        rows.update({
            2: ("C", "S", p2.digest(repeated), None),
            3: ("C", "other", p2.digest(foreign), None),
            4: ("other", "S", p2.digest(foreign), None),
            5: ("C", "S", "no match", None),
        })

    counts = {
        "both_new": 1, "both_known": 2, "p2_known_engine_stored": 0, "p2_new_engine_known": 0,
        "deferred": 0, "error": 0, "unmatched_stored": 1,
    }
    assert shadow.turns == [{"turn": 1, "phase": "score"} | counts]
    assert shadow.result(shadow.checkpoints)["totals"] == counts


def test_shadow_records_mapping_failure_and_continues(monkeypatch):
    verdicts = [SimpleNamespace(verdict="new", reason=None)]
    monkeypatch.setattr(p2, "classify", lambda *_: verdicts)
    engine = SimpleNamespace(_conversation_id="C", _session_id="S")
    messages = [{"role": "user", "content": "message"}]
    rows = {}
    shadow = p2.Observation(True)
    with shadow.observe(engine, rows.copy, messages, turn=1, phase="score"):
        rows[1] = ("C", "S", p2.digest(messages[0]), "{")
    with shadow.observe(engine, rows.copy, messages, turn=2, phase="score"):
        rows[2] = ("C", "S", p2.digest(messages[0]), None)

    assert shadow.errors == [{
        "turn": 1, "phase": "score", "type": "JSONDecodeError",
        "message": "Expecting property name enclosed in double quotes: line 1 column 2 (char 1)",
    }]
    assert shadow.turns[0] == {"turn": 1, "phase": "score"} | dict.fromkeys(p2.BUCKETS, 0) | {"error": 1}
    assert shadow.turns[1]["both_new"] == 1
    assert shadow.result(shadow.checkpoints)["verdicts"] == {"new": 1, "skip": 0, "replay": 0}


@pytest.mark.parametrize(("failure", "exit_code", "error_type"), [
    ("nonzero", 1, "CalledProcessError"),
    ("launch", 0, "OSError"),
    ("missing", 1, "FileNotFoundError"),
    ("malformed", 0, "ValueError"),
])
def test_cli_keeps_both_cards_when_baseline_is_unavailable(monkeypatch, tmp_path, failure, exit_code, error_type):
    card = {
        "wall_seconds": 0.1, "max_copies": None, "scenario": {"store_windows": []},
        "store": {"duplicated": exit_code, "rows_added_minus_new_host_rows": 0},
    }

    def baseline_run(command, *, check):
        assert check and "--p2-baseline" in command
        if failure == "nonzero":
            raise run.subprocess.CalledProcessError(2, command)
        if failure == "launch":
            raise OSError("x" * 180)
        if failure == "malformed":
            baseline = tmp_path / "p2-baseline"
            baseline.mkdir()
            (baseline / "p2-checkpoints.json").write_text("null")

    monkeypatch.setattr(run, "run", lambda *_: card.copy())
    monkeypatch.setattr(run.subprocess, "run", baseline_run)
    monkeypatch.setattr(report, "table", lambda received: report.p2_table(received["p2_shadow"]))
    assert run.main(["--tree", ".", "--config", "default", "--out", str(tmp_path), "--p2-shadow"]) == exit_code
    shadow = json.loads((tmp_path / "card.json").read_text())["p2_shadow"]
    assert shadow["neutral"] is None
    assert shadow["baseline_error"]["type"] == error_type
    if failure == "launch":
        assert shadow["baseline_error"]["message"] == "x" * 160
    assert "Neutral against the no-P2 run: unavailable." in (tmp_path / "card.md").read_text()


def test_overlay_baseline_child_accepts_its_command_with_the_system_row_predicate(monkeypatch, tmp_path):
    # The no-P2 baseline drops the overlay switches, so it must also drop the predicate that needs the overlay.
    launched = []

    def capture(command, *, check):
        launched.append(command)
        raise OSError("captured")

    monkeypatch.setattr(run, "run", lambda *_: {"wall_seconds": 0.1})
    monkeypatch.setattr(run.subprocess, "run", capture)
    monkeypatch.setattr(report, "table", lambda _: "")
    monkeypatch.setattr(report, "exit_code", lambda _: 0)
    out = tmp_path / "card"
    out.mkdir()
    run.main(["--tree", ".", "--config", "default", "--out", str(out), "--p2-overlay", "--system-row-predicate"])
    command, = launched
    assert "--p2-baseline" in command and "--system-row-predicate" not in command
    (out / "p2-baseline").mkdir()
    assert run.main(command[4:]) == 0
    assert (out / "p2-baseline" / "p2-checkpoints.json").exists()


def test_cli_default_writes_only_the_existing_report(monkeypatch, tmp_path):
    card = {"wall_seconds": 0.1}

    def baseline_run(args, shadow):
        assert not args.p2_shadow
        assert not args.p2_overlay
        assert shadow is None
        return card.copy()

    monkeypatch.setattr(run, "run", baseline_run)
    monkeypatch.setattr(report, "table", lambda received: "original report\n" if received == card else "")
    monkeypatch.setattr(report, "exit_code", lambda _: 0)
    assert run.main(["--tree", ".", "--config", "default", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "card.json").read_text() == json.dumps(card, indent=2, sort_keys=True) + "\n"
    assert (tmp_path / "card.md").read_text() == "original report\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["card.json", "card.md"]
