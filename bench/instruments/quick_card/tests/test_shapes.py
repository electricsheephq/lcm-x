import json
import sqlite3
import sys
from contextlib import closing
from importlib import import_module
from types import ModuleType, SimpleNamespace

import pytest

from bench.instruments.gate_kit.live_rows import build, shape
from bench.instruments.quick_card import report, run, scenario

KIT = build.scaled(run.rt.load_kit(), scenario.SCALE)
REAL_RUN = run.run
SHAPE_OPTIONS = ["--turns", "66", "--restart-after=10,13,45", "--restart-form", "unchanged", "--restart-clearing", "kit",
                 "--same-reply", "--leading-system"]


def small_view():
    view = [dict(scenario.SYSTEM_ROW), {"role": "user", "content": "q", "timestamp": 100}]
    for index in range(3):
        view.extend(({"role": "assistant", "content": "", "timestamp": 101 + 2 * index,
                      "tool_calls": [{"id": f"c{index}", "type": "function", "function": {"name": "read"}}]},
                     {"role": "tool", "content": f"result {index}", "tool_call_id": f"c{index}",
                      "tool_name": "read", "timestamp": 102 + 2 * index}))
    return view + [{"role": "assistant", "content": "Done.", "timestamp": 129}]


def parsed(monkeypatch, tmp_path, *argv):
    seen = {}

    def fake_run(args, shadow):
        seen["args"] = args
        return {"wall_seconds": 0.1}

    monkeypatch.setattr(run, "run", fake_run)
    monkeypatch.setattr(report, "table", lambda _: "")
    monkeypatch.setattr(report, "exit_code", lambda _: 0)
    tmp_path.mkdir(parents=True, exist_ok=True)
    run.main(["--tree", ".", "--config", "default", "--out", str(tmp_path), *argv])
    return seen["args"]


@pytest.mark.parametrize("form", scenario.RESTART_FORMS)
def test_restart_forms(form):
    view = small_view()
    sent = json.dumps(view)
    reloaded, _ = scenario.restart_view(KIT, view, shape_name="restart", form=form)
    assert json.dumps(view) == sent
    assert reloaded[:2] == view[:2]  # the system row and the user row keep their form and stamp
    tools = [row["content"] for row in reloaded if row["role"] == "tool"]
    if form == "unchanged":
        assert reloaded == view and reloaded[2] is not view[2]
        return
    assert tools == [shape.PRUNED_PLACEHOLDER, shape.PRUNED_PLACEHOLDER, "result 2"]
    stamped = [("timestamp" in row) for row in reloaded[2:]]
    assert stamped == [form == "stamped-cleared"] * 7


@pytest.mark.parametrize("form", ["kit", "stamped-cleared"])
def test_restart_clearing_modes(monkeypatch, tmp_path, form):
    view = small_view()
    view[5]["content"] = "b" * 201
    default = parsed(monkeypatch, tmp_path / "host")
    legacy = parsed(monkeypatch, tmp_path / "kit", "--restart-clearing", "kit")
    assert (default.restart_clearing, legacy.restart_clearing) == ("host", "kit")

    product = SimpleNamespace(_HERMES_PRUNE_MIN_CHARS=200, _HERMES_SALVAGE_KEEP_RECENT_TOOLS=2)
    host_kit = scenario.host_clearing(KIT, product)
    assert host_kit["restart_form"]["prune_min_chars"] == product._HERMES_PRUNE_MIN_CHARS
    assert host_kit["restart_form"]["prune_keep_recent_tools"] == product._HERMES_SALVAGE_KEEP_RECENT_TOOLS
    assert scenario.restart_view(host_kit, view, shape_name="restart", form=form)[0][3]["content"] == "result 0"
    assert scenario.restart_view(host_kit, view, shape_name="restart", form=form)[0][5]["content"] == "b" * 201
    view[3]["content"] = "a" * 201
    host_rows, _ = scenario.restart_view(host_kit, view, shape_name="restart", form=form)
    # Both long outputs are the newest two before the prune position, so the host's salvage leaves them whole.
    assert [host_rows[i]["content"] for i in (3, 5, 7)] == ["a" * 201, "b" * 201, "result 2"]
    kit_rows, _ = scenario.restart_view(KIT, view, shape_name="restart", form=form)
    assert [kit_rows[i]["content"] for i in (3, 5, 7)] == [shape.PRUNED_PLACEHOLDER] * 2 + ["result 2"]

    longer = small_view()
    done = longer.pop()
    for index in (3, 4):
        longer.extend(({"role": "assistant", "content": "", "timestamp": 101 + 2 * index,
                        "tool_calls": [{"id": f"c{index}", "type": "function", "function": {"name": "read"}}]},
                       {"role": "tool", "content": "", "tool_call_id": f"c{index}",
                        "tool_name": "read", "timestamp": 102 + 2 * index}))
    longer.append(done)
    tools = (3, 5, 7, 9, 11)
    for i in tools:
        longer[i]["content"] = "x" * 201
    host_rows, _ = scenario.restart_view(host_kit, longer, shape_name="restart", form=form)
    # Three tool results sit before the prune position: the oldest is cleared, the newest two there stay whole.
    assert [host_rows[i]["content"] == shape.PRUNED_PLACEHOLDER for i in tools] == [True, False, False, False, False]
    kit_rows, _ = scenario.restart_view(KIT, longer, shape_name="restart", form=form)
    assert [kit_rows[i]["content"] == shape.PRUNED_PLACEHOLDER for i in tools] == [True, True, True, False, False]


@pytest.fixture
def product_reconcile(monkeypatch):
    package = ModuleType("_quick_card_reconcile_test_tree")
    package.__path__ = [str(run.rt.REPO)]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    return import_module(f"{package.__name__}.reconcile")


def test_host_clearing_limits_match_product(product_reconcile):
    assert product_reconcile._HERMES_PRUNE_MIN_CHARS == 200
    assert product_reconcile._HERMES_SALVAGE_KEEP_RECENT_TOOLS == 2


def test_same_reply_keeps_distinct_stamps():
    replies = [reply[-1] for _, reply in scenario.turns(KIT, 3, same_reply=True)]
    assert [row["content"] for row in replies] == ["Done."] * 3
    assert len({row["timestamp"] for row in replies}) == 3
    assert [reply[-1]["content"] for _, reply in scenario.turns(KIT, 2)] == ["Quick card reply 1", "Quick card reply 2"]


@pytest.mark.parametrize("form", ["kit", "stamped-cleared"])
def test_leading_system_is_sent_once_and_reported_after_a_restart(monkeypatch, form):
    views = []

    def drive(engine, kit, view, user, reply, number, args, leaf_prep, passes=None, shadow=None):
        views.append(view)
        return view + [user] + reply

    engine = SimpleNamespace(ingest=lambda rows: None, shutdown=lambda: None)
    monkeypatch.setattr(run, "drive_turn", drive)
    monkeypatch.setattr(run.rt, "engine", lambda *_: engine)
    monkeypatch.setattr(run.rt, "host_state_db", lambda *_: None)
    monkeypatch.setattr(run.rt, "stored_identity", lambda _: [])
    args = SimpleNamespace(shape="restart", inject=None, restart_after=(2,), restart_form=form,
                           screenshot_turns=(), leading_system=True)
    windows = report.StoreWindows()
    _, view, _, _ = run.build_session(None, None, KIT, run.Path("home"), args, None, scenario.turns(KIT, 3), 3,
                                      windows)
    assert views[0] == [scenario.SYSTEM_ROW]
    assert [sum(row["role"] == "system" for row in seen) for seen in views[1:]] == [1, 1]
    restart, = [window for window in windows.windows if "phase" in window]
    assert restart["after_turn"] == 2 and restart["head_role"] == "system" and restart["system_index"] == 0
    assert restart.get("form", "kit") == form and ("form" in restart) == (form != "kit")


def test_head_row_after_a_pass(monkeypatch):
    def host_turn(engine, pre, post, kit):
        passes.append({})
        return {"returned": pre[2:]}

    passes = []
    monkeypatch.setattr(run, "host_turn", host_turn)
    engine = SimpleNamespace(_prepare_leaves_after_turn=lambda _: None,
                             _config=SimpleNamespace(background_leaf_prep_enabled=False))
    args = SimpleNamespace(leading_system=True, smoke=True)
    view = [dict(scenario.SYSTEM_ROW), {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    run.drive_turn(engine, KIT, view, {"role": "user", "content": "c"}, [], 7, args, None, passes)
    assert passes == [{"turn": 7, "head_role": "assistant", "system_index": None}]
    assert run.real_compactions([{"turn": 3, "leaf_passes": 0, "summary_calls": 0, "prepared_promoted": 0},
                                 {"turn": 5, "leaf_passes": None, "summary_calls": 2},
                                 {"turn": 9, "leaf_passes": 0, "summary_calls": 0, "prepared_promoted": 1}]) == [5, 9]
    # A pass counts when it stored a summary: an attempted or cut call alone is not a compaction.
    assert run.real_compactions([
        {"turn": 11, "sweep_ran": True, "leaf_passes": 0, "condensation_passes": 0, "summary_calls": 2, "summary_calls_cut": 2},
        {"turn": 12, "leaf_passes": None, "summary_calls": 2, "summary_calls_cut": 2},
        {"turn": 13, "sweep_ran": True, "leaf_passes": 0, "condensation_passes": 1, "summary_calls": 0},
        {"turn": 14, "sweep_ran": True, "leaf_passes": 0, "condensation_passes": 0, "summary_calls": 3, "summary_calls_cut": 1},
    ]) == [13]


def test_turns_moves_the_injection_and_the_smoke_caps(monkeypatch, tmp_path):
    default = parsed(monkeypatch, tmp_path / "a")
    assert (default.turns, default.turns_given, run.injection_turn(default)) == (scenario.TURNS, False, 11)
    longer = parsed(monkeypatch, tmp_path / "b", "--turns", "66")
    assert (longer.turns, longer.turns_given, run.injection_turn(longer)) == (66, True, 33)
    assert run.smoke_guards() == run.SMOKE_GUARDS
    assert run.smoke_guards(20) == run.SMOKE_GUARDS
    assert run.smoke_guards(79) == {"LCM_BACKGROUND_LEAF_PREP_MAX_CALLS": "158", "LCM_SUMMARY_SPEND_MAX_CALLS": "237"}
    with pytest.raises(SystemExit):
        parsed(monkeypatch, tmp_path / "c", "--turns", "0")


@pytest.mark.parametrize(("argv", "expected", "given"), [
    ((), (10, 13), False),
    (("--shape", "aligned"), (), False),
    (("--shape", "kit"), (), False),
    (("--restart-after", "35,10, 13"), (10, 13, 35), True),
    (("--restart-after", ""), (), True),
    (("--shape", "aligned", "--restart-after", "35"), (35,), True),
    (("--turns", "66", "--restart-after", "79"), (79,), True),
])
def test_restart_after_parsing(monkeypatch, tmp_path, argv, expected, given):
    args = parsed(monkeypatch, tmp_path, *argv)
    assert (args.restart_after, args.restart_after_given) == (expected, given)


@pytest.mark.parametrize("argv", [
    ("--restart-after", "x"), ("--restart-after", "0"), ("--restart-after", "36"),
    ("--turns", "66", "--restart-after", "80"), ("--shape", "kit", "--restart-after", "23"),
    ("--shape", "kit", "--leading-system"),
])
def test_restart_after_bounds(monkeypatch, tmp_path, argv):
    with pytest.raises(SystemExit):
        parsed(monkeypatch, tmp_path, *argv)


def test_build_and_baseline_commands_carry_every_shape_option(monkeypatch, tmp_path):
    commands = []

    def launch(command, *, check):
        commands.append(command)
        if "--build-only" in command:
            (tmp_path / "build" / "build-handoff.json").write_text("{}")
        else:
            raise OSError("no baseline")

    monkeypatch.setattr(run.subprocess, "run", launch)
    args = parsed(monkeypatch, tmp_path / "card", "--p2-shadow", *SHAPE_OPTIONS)
    (tmp_path / "build").mkdir()
    args.build_tree = "."
    run.build_in_subprocess(args, tmp_path / "build")
    baseline, build_only = commands
    for command in (baseline, build_only):
        assert all(option in command for option in SHAPE_OPTIONS)
        assert command[command.index("--restart-clearing") + 1] == "kit"
    assert run.shape_argv(parsed(monkeypatch, tmp_path / "plain")) == []


def test_same_reply_matches_each_reply_to_its_own_stamp(tmp_path):
    db = tmp_path / "store.db"
    done = ("C", "S", run.digest({"role": "assistant", "content": "Done."}), None)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE messages (store_id INTEGER PRIMARY KEY, role TEXT, content TEXT, observed_at REAL)")
        conn.executemany("INSERT INTO messages VALUES (?, 'assistant', 'Done.', ?)",
                         [(1, 100.0), (2, 200.0), (3, 300.0), (4, 200.0), (5, 200.0), (6, None), (7, None), (8, None)])
    before = {1: done}
    legit, doubled = before | {2: done, 3: done}, before | {4: done, 5: done}  # 5 doubles 4; turn 300 is missing
    assert report.scored_growth(before, legit, 2)["duplicated"] == 2  # role and content alone cannot tell them apart
    stamped = run.stamped_replies(db, before)
    assert report.scored_growth(stamped, run.stamped_replies(db, legit), 2)["duplicated"] == 0
    assert report.scored_growth(stamped, run.stamped_replies(db, doubled), 2)["duplicated"] == 1
    assert run.stamped_replies(db, {9: ("C", "S", "other", None)}) == {9: ("C", "S", "other", None)}
    # An unstamped copy (a timestamp-stripped re-send) stored during scoring is a duplicate outright.
    unstamped = run.unstamped_replies(db)
    assert unstamped == {6, 7, 8}
    before = {1: done, 8: done}
    stamped = run.stamped_replies(db, before)
    for extra, expected in [({}, 0), ({6: done}, 1), ({6: done, 7: done}, 2)]:
        after = run.stamped_replies(db, legit | {8: done} | extra)
        assert report.scored_growth(stamped, after, 2, (), unstamped)["duplicated"] == expected
    assert report.scored_growth(before, legit, 2, (), {8}) == report.scored_growth(before, legit, 2)  # 8 predates scoring
    # The case the outright rule exists for: no unstamped row before scoring, one stored during it.
    first = run.stamped_replies(db, {1: done})
    after = run.stamped_replies(db, legit | {6: done})
    assert report.scored_growth(first, after, 3)["duplicated"] == 0  # the keyed count alone misses it
    assert report.scored_growth(first, after, 3, (), unstamped)["duplicated"] == 1


def test_scored_restart_is_in_the_restart_accounting_not_in_scored_growth():
    windows = [{"window": "first warm-up ingest", "rows_added": 40},
               {"window": "build restart after turn 10", "phase": "build", "rows_added": 1},
               {"window": "build restart after turn 13", "phase": "build", "rows_added": 0},
               {"window": "scored turn 32", "rows_added": 14},
               {"window": "score restart after turn 45", "phase": "scored", "rows_added": 2}]
    accounting = report.restart_accounting(windows)
    assert accounting["cold_restarts"] == 3 and accounting["cold_bind_copies"] == 3
    assert accounting["restarts_by_phase"] == {"build": 2, "score": 0, "scored": 1}
    assert report.restart_accounting(windows[:4])["restarts_by_phase"] == {"build": 2, "score": 0}
    before, after = {1: "a"}, {1: "a", 2: "b", 3: "a", 4: "b"}
    growth = report.scored_growth(before, after, 1, restart_rows={3, 4})
    assert growth == {"rows_added": 1, "rows_added_including_restart_copies": 3, "new_host_rows": 1,
                      "rows_added_minus_new_host_rows": 0, "duplicated": 0}
    assert growth["rows_added"] - growth["new_host_rows"] == growth["rows_added_minus_new_host_rows"]
    assert report.scored_growth(before, after, 3, restart_rows={9}).keys() == {
        "new_host_rows", "rows_added_minus_new_host_rows", "duplicated"}


def test_restarts_report_the_form_each_restart_used(monkeypatch, tmp_path):
    windows = [{"window": "build restart 1", "phase": "build", "rows_added": 0},
               {"window": "score restart after turn 11", "phase": "scored", "rows_added": 2, "form": "stamped-cleared"}]
    args = parsed(monkeypatch, tmp_path / "a", "--shape", "kit", "--restart-form", "stamped-cleared",
                  "--restart-after", "11")
    assert [entry["form"] for entry in run.shape_fields(args, [], windows)["restarts"]] == ["kit", "stamped-cleared"]
    with pytest.raises(SystemExit):
        parsed(monkeypatch, tmp_path / "b", "--shape", "kit", "--restart-form", "stamped-cleared")


@pytest.mark.parametrize(("turns", "refused"), [("13", False), ("3,10", False), ("14", True), ("20", True)])
def test_screenshot_turns_must_reach_a_restart(monkeypatch, tmp_path, turns, refused):
    argv = ("--shape", "screenshot-restart", "--turns", "66", "--screenshot-turns", turns)
    if refused:
        with pytest.raises(SystemExit):
            parsed(monkeypatch, tmp_path, *argv)
    else:
        assert parsed(monkeypatch, tmp_path, *argv).screenshot_turns == tuple(map(int, turns.split(",")))


@pytest.mark.parametrize("argv", [("--shape", "screenshot-restart", "--restart-after", "10,13"),
                                  ("--shape", "screenshot-restart-parts", "--restart-form", "unchanged")])
def test_screenshot_shapes_refuse_restart_options(monkeypatch, tmp_path, argv):
    with pytest.raises(SystemExit):
        parsed(monkeypatch, tmp_path, *argv)


def test_system_row_predicate_requires_the_overlay(monkeypatch, tmp_path, capsys):
    # Only the overlay reads the predicate, so the flag alone must not run a card that silently ignores it.
    with pytest.raises(SystemExit, match="2"):
        parsed(monkeypatch, tmp_path, "--system-row-predicate")
    assert "--system-row-predicate requires --p2-overlay" in capsys.readouterr().err


@pytest.mark.parametrize("shape_name", scenario.SCREENSHOT_REPLAY)
def test_screenshot_shapes_require_kit_clearing(monkeypatch, tmp_path, capsys, shape_name):
    argv = ("--shape", shape_name)
    assert parsed(monkeypatch, tmp_path / "default", *argv).restart_clearing == "kit"
    assert parsed(monkeypatch, tmp_path / "kit", *argv, "--restart-clearing", "kit").restart_clearing == "kit"
    with pytest.raises(SystemExit, match="2"):
        parsed(monkeypatch, tmp_path / "host", *argv, "--restart-clearing", "host")
    assert "the screenshot shapes require --restart-clearing kit" in capsys.readouterr().err


def test_drop_row_at_restart_needs_a_warm_up_restart(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        parsed(monkeypatch, tmp_path / "a", "--restart-after", "", "--inject", "drop-row-at-restart")
    with pytest.raises(SystemExit):
        parsed(monkeypatch, tmp_path / "b", "--restart-after", "20", "--inject", "drop-row-at-restart")
    args = parsed(monkeypatch, tmp_path / "c", "--shape", "aligned", "--restart-after", "5",
                  "--inject", "drop-row-at-restart")
    assert args.restart_after == (5,)


def test_kit_restart_form_reaches_the_build_child(monkeypatch, tmp_path):
    form = ("--shape", "kit", "--restart-form", "unchanged")
    with pytest.raises(SystemExit):
        parsed(monkeypatch, tmp_path / "a", *form)  # standalone: no restart would use the form
    # A two-tree run hands the form to its build child; the parent's score-start restart uses it.
    assert parsed(monkeypatch, tmp_path / "b", *form, "--build-only").restart_form == "unchanged"


@pytest.mark.parametrize("inject", ["drop-row", "change-scored-row"])
def test_scored_injection_needs_an_injection_turn(monkeypatch, tmp_path, inject):
    with pytest.raises(SystemExit):
        parsed(monkeypatch, tmp_path / "a", "--turns", "1", "--inject", inject)
    assert parsed(monkeypatch, tmp_path / "b", "--turns", "2", "--inject", inject).turns == 2


def test_default_card_has_no_shape_keys(monkeypatch, tmp_path):
    windows = [{"window": "build restart after turn 10", "phase": "build", "rows_added": 0}]
    passes = [{"turn": 22, "leaf_passes": 8, "summary_calls": 8, "prepared_promoted": 0}]
    assert run.shape_fields(parsed(monkeypatch, tmp_path / "a"), passes, windows) == {}
    fields = run.shape_fields(parsed(monkeypatch, tmp_path / "b", "--same-reply"), passes, windows)
    assert fields == {"real_compactions": [22], "restarts": [
        {"window": "build restart after turn 10", "form": "kit", "cold_bind_copies": 0}]}


@pytest.mark.parametrize(("argv", "total"), [((), None), (("--turns", "66"), 79)])
def test_run_hands_the_turn_caps_to_the_engine_environment(monkeypatch, tmp_path, argv, total):
    class Stop(Exception):
        pass

    def isolate(home, arm):
        raise Stop(arm)

    for name in ("HOME", "HERMES_HOME", "TMPDIR"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setattr(run, "isolate", isolate)
    args = parsed(monkeypatch, tmp_path / "parse", "--smoke", *argv)
    args.out = tmp_path / "out"
    with pytest.raises(Stop) as stopped:
        REAL_RUN(args)
    assert stopped.value.args[0] == run.smoke_guards(total)


@pytest.mark.parametrize("clearing", ["host", "kit"])
def test_run_accounts_a_restart_after_a_scored_turn(monkeypatch, tmp_path, clearing, product_reconcile):
    rows = {}
    restart_forms = []
    restart_view = scenario.restart_view

    def capture_restart_form(kit, *args, **kwargs):
        restart_forms.append(kit["restart_form"])
        return restart_view(kit, *args, **kwargs)

    def store(count, logical=None):
        for _ in range(count):
            rows[len(rows) + 1] = logical or f"row {len(rows) + 1}"

    def build_session(engine_module, config, kit, home, args, leaf_prep, turns, warmup, windows, shadow=None):
        for number in range(1, warmup + 1):
            next(turns)
            store(14)
            windows.record(f"warm-up turn {number}", list(rows.items()))
            if number in args.restart_after:
                windows.record(f"build restart after turn {number}", list(rows.items()), phase="build")
        return engine, [], None, None

    def drive(engine, kit, view, user, reply, number, args, leaf_prep, passes=None, shadow=None):
        store(1 + len(reply))
        return view

    engine = SimpleNamespace(ingest=lambda view: store(2, "row 1"), shutdown=lambda: None, threshold_tokens=1,
                             context_length=1, _config=SimpleNamespace(background_leaf_prep_enabled=False))
    for name in ("HOME", "HERMES_HOME", "TMPDIR"):
        monkeypatch.setenv(name, str(tmp_path))
    for name, value in {"isolate": lambda *_: None, "import_module": {"hermes_lcm.reconcile": product_reconcile, "hermes_lcm.leaf_prep": None}.__getitem__,
                        "build_session": build_session,
                        "observe_passes": lambda *_: None, "drive_turn": drive, "start_rows": lambda *_: {},
                        "pressure": lambda *_: 0, "asdict": lambda _: {},
                        "scored_row_keys": lambda _: dict(rows)}.items():
        monkeypatch.setattr(run, name, value)
    for owner, name, value in [(run.rt, "load", lambda *_: (None, None, None)), (run.rt, "config_for", lambda *_: None),
                               (run.rt, "engine", lambda *_: engine), (run.rt, "stored_identity", lambda _: list(rows.items())),
                               (run.rt.driver, "tree_identity", lambda _: {}), (run.rt.aux, "configure", lambda **_: None),
                               (run.report, "output_paths", lambda *_: dict.fromkeys(run.KIT_OVERRIDES))]:
        monkeypatch.setattr(owner, name, value)
    monkeypatch.setattr(scenario, "restart_view", capture_restart_form)
    clearing_args = ["--restart-clearing", "kit"] if clearing == "kit" else []
    args = parsed(monkeypatch, tmp_path / "parse", "--smoke", "--turns", "3", "--restart-after", "10,13,15",
                  *clearing_args)
    args.out = tmp_path / "out"
    monkeypatch.setattr(run.logging.getLogger("hermes_lcm"), "handlers", [])  # restored after the test
    card = REAL_RUN(args)
    assert card["restart_clearing"] == clearing
    restart_form, = restart_forms
    if clearing == "host":
        assert restart_form["prune_min_chars"] == 200
        assert restart_form["prune_keep_recent_tools"] == 2
        assert card["restart_clearing_limits"] == {"min_chars": 200, "keep_recent_tools": 2}
    else:
        assert "prune_min_chars" not in restart_form
        assert "prune_keep_recent_tools" not in restart_form
        assert "restart_clearing_limits" not in card
    scored, = [window for window in card["scenario"]["store_windows"] if window.get("phase") == "scored"]
    assert scored["window"] == "score restart after turn 15" and scored["rows_added"] == 2
    assert card["scenario"]["restarts_by_phase"] == {"build": 2, "score": 0, "scored": 1}
    assert card["scenario"]["cold_restarts"] == 3 and card["store"]["cold_bind_copies"] == 2
    assert card["store"]["duplicated"] == 0 and card["store"]["rows_added_minus_new_host_rows"] == 0
    assert (card["store"]["rows_added"], card["store"]["rows_added_including_restart_copies"]) == (42, 44)
