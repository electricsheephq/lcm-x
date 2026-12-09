import json
from types import SimpleNamespace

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

    def fail(*_):
        raise ValueError("x" * 140)

    monkeypatch.setattr(p2, "classify", fail)
    with shadow.observe(engine, rows.copy, messages, turn=2, phase="score"):
        rows[5] = ("C", "S", "turn still ran", None)
    card = shadow.result(shadow.checkpoints)
    assert card["totals"] == dict.fromkeys(p2.BUCKETS, 1)
    assert card["reasons"] == {"unspecified": 1, "window": 1, "prefix": 2, "deferred": 1}
    assert card["errors"] == [{"turn": 2, "phase": "score", "type": "ValueError", "message": "x" * 120}]
    assert card["neutral"] is True
    assert "first_difference" not in card
    rendered = report.p2_table(card)
    for bucket in p2.BUCKETS:
        assert f"| `{bucket}` | 1 |" in rendered
    assert "P2 known, engine stored: build-restart turn 1 (1)." in rendered
    assert "Neutral against the no-P2 run: yes." in rendered

    baseline = shadow.checkpoints[:1] + [shadow.checkpoints[1] | {"row_keys": "different"}]
    changed = shadow.result(baseline)
    assert changed["neutral"] is False
    assert changed["first_difference"] == {"turn": 2, "phase": "score"}
    assert "First difference: score turn 2." in report.p2_table(changed)


def test_cli_default_writes_only_the_existing_report(monkeypatch, tmp_path):
    card = {"wall_seconds": 0.1}

    def baseline_run(args, shadow):
        assert not args.p2_shadow
        assert shadow is None
        return card.copy()

    monkeypatch.setattr(run, "run", baseline_run)
    monkeypatch.setattr(report, "table", lambda received: "original report\n" if received == card else "")
    monkeypatch.setattr(report, "exit_code", lambda _: 0)
    assert run.main(["--tree", ".", "--config", "default", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "card.json").read_text() == json.dumps(card, indent=2, sort_keys=True) + "\n"
    assert (tmp_path / "card.md").read_text() == "original report\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["card.json", "card.md"]
