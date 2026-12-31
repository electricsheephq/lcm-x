"""Generated-store proofs for opt-in UTC rollup inputs (#3666)."""

import hashlib
import json
import os
import re
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hermes_lcm import db_bootstrap, escalation, recent, rollup_builder, rollup_store, tokens
from hermes_lcm.command import _rollups_rebuild_text
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.rollup_builder import build_day, build_month, build_week, run_rollup_maintenance
from hermes_lcm.rollup_store import RollupStore
from hermes_lcm.store import MessageStore
from hermes_lcm.summary_attempt import SummaryAttempt, SummaryTiming
from hermes_lcm.tokens import count_tokens

SCOPE = "generated-scope"
MONTH = date(2026, 11, 1)
MONDAY = date(2026, 11, 2)
FRIDAY = date(2026, 11, 6)
SATURDAY = date(2026, 11, 7)
SUNDAY = date(2026, 11, 8)
LAST = date(2026, 11, 30)
MONTH_RUN_START = datetime(2026, 12, 7, 12, tzinfo=timezone.utc)


@pytest.fixture
def parts(tmp_path, monkeypatch):
    class Clock(datetime):
        current = datetime(2026, 12, 3, 12, tzinfo=timezone.utc)

        @classmethod
        def now(cls, tz=None):
            return cls.current.astimezone(tz)

    monkeypatch.setattr(rollup_builder, "datetime", Clock)
    monkeypatch.setattr(rollup_store, "datetime", Clock)
    path = tmp_path / "rollups.db"
    messages = MessageStore(path)
    dag = SummaryDAG(path)
    store = RollupStore(path)
    config = LCMConfig(database_path=str(path), summary_prompt_version=1)
    config.l3_truncate_tokens = 1  # Short weeks and months are asked for here, not stored as they are.
    # Also runs against the pinned base, where setting this attribute has no effect.
    config.rollup_from_first_level = True
    config.recent_other_chats = False
    try:
        yield store, dag, config, Clock
    finally:
        store.close()
        dag.close()
        messages.close()


def _ts(day, hour=12):
    return datetime.combine(day, datetime.min.time(), timezone.utc).timestamp() + 3600 * hour


def _node(dag, text, stamps, *, scope=SCOPE, depth=0, children=()):
    ids = list(children)
    if not depth:
        with dag.connection:
            ids = [
                dag.connection.execute(
                    "INSERT INTO messages(session_id, role, content, timestamp) VALUES (?, 'user', ?, ?)",
                    (scope, text, stamp),
                ).lastrowid for stamp in stamps
            ]
    return dag.add_node(SummaryNode(
        session_id=scope, summary=text, source_ids=ids, source_type="nodes" if depth else "messages",
        depth=depth, token_count=12, source_token_count=24, created_at=max(stamps),
        earliest_at=min(stamps), latest_at=max(stamps),
    ))


def _row(parts, kind, day):
    return parts[0].get_rollup(kind, day.isoformat(), SCOPE)


def _build(parts, fn, day, model, **kwargs):
    store, dag, config, _ = parts
    return fn(store, dag, config, SCOPE, day, summarizer=model, **kwargs)


def test_first_level_day_copy_omits_source_numbers(parts):
    _node(parts[1], "Green.\n#12-15, 2026-11-02", [_ts(MONDAY)])
    # Copy the body only. A copy including the request headers is refused.
    row = _build(parts, build_day, MONDAY, lambda text, **kw: (text[text.index("Green."):], 1))
    assert row["summary"] == "Green."


class Model:
    def __init__(self, answer="Dated account."):
        self.answer = answer
        self.requests = []

    def __call__(self, text, **kwargs):
        self.requests.append(text)
        if callable(self.answer):
            return self.answer(text, kwargs)
        return self.answer, 1


def test_week_omits_source_numbers_copied_into_an_older_day(parts):
    _node(parts[1], "Green.", [_ts(MONDAY)])
    _build(parts, build_day, MONDAY, Model("Green.\n#12-15, 2026-11-02"))
    model = Model()
    _build(parts, build_week, MONDAY, model)
    assert "Green." in model.requests[0] and "#12-15" not in model.requests[0]


@pytest.fixture
def fixed_bootstrap_time(monkeypatch):
    # This fixture runs before parts opens the store and stamps the FTS health keys.
    clock = Mock(wraps=db_bootstrap.time)
    clock.time.return_value = MONTH_RUN_START.timestamp()
    monkeypatch.setattr(db_bootstrap, "time", clock)


@pytest.mark.usefixtures("fixed_bootstrap_time")
@pytest.mark.parametrize("zone", ["UTC", "Asia/Tokyo"])
def test_off_equals_main_over_a_month(parts, monkeypatch, zone):
    store, dag, config, clock = parts
    # Main has no such setting and ignores this attribute.
    config.rollup_from_first_level = False
    # The display zone alone must leave every day, row and request as main has them (#3280).
    # Main gives these digests for both zones.
    config.summary_time_zone = zone
    # Main's requests had 120 seconds. That limit, set by hand, brings back every request as it was.
    config.config_sources = {**config.config_sources, "summary_timeout_ms": "env:LCM_SUMMARY_TIMEOUT_MS"}
    config.summary_model = "generated-model"
    config.rollup_builds_per_pass = 8
    config.rollup_daily_target_tokens = config.rollup_daily_max_tokens = 64
    clock.current = MONTH_RUN_START
    monkeypatch.setattr(recent, "datetime", clock)
    monkeypatch.setattr(recent, "monotonic", lambda: 0.0)
    monkeypatch.setattr(rollup_builder, "monotonic", lambda: 0.0)
    # Pin the built-in estimator so an optional tokenizer cannot affect the snapshot.
    monkeypatch.setattr(tokens, "_get_encoder", lambda: None)
    monkeypatch.setattr(tokens, "_encoder_generation", -1)

    requests = []

    def model(prompt, max_tokens, **options):
        requests.append(dict(prompt=prompt, max_tokens=max_tokens, **options))
        if "Build raises." in prompt:
            raise RuntimeError("generated build failure")
        reply, error = f"Generated account {len(requests)}.", None
        if "Unusable reply." in prompt:
            reply = None
        if "Size refusal." in prompt:
            reply, error = None, RuntimeError("maximum context length exceeded")
        return SummaryAttempt(reply, error, {}, "", SummaryTiming(0.0, None, False))

    monkeypatch.setattr(escalation, "_invoke_summary_attempt", model)

    def maintain(scope=SCOPE, *, seed=()):
        for _ in range(12):
            if not run_rollup_maintenance(dag, config, scope, seed=seed):
                return
            seed = ()
        pytest.fail("generated rollup maintenance did not settle")

    # Start with November and the first three days of December. Saturday is empty.
    days = [MONTH + timedelta(days=offset) for offset in range(33)]
    leaves = {
        day: _node(dag, f"Notebook entry for {day} records the parser and fixture work.", [_ts(day)])
        for day in days if day != SATURDAY
    }
    merged_days = days[1:5]
    _node(dag, "Merged accounts of parser work over four days.", [_ts(day) for day in merged_days],
          depth=1, children=[leaves[day] for day in merged_days])
    _node(dag, "Midnight handover on the parser work.", [_ts(SUNDAY, 23), _ts(SUNDAY + timedelta(days=1), 0)])
    maintain(seed=tuple(("day", day.isoformat()) for day in days))

    # Publish a late summary for a day that already has rollups.
    clock.current += timedelta(hours=2)
    late_day = date(2026, 11, 12)
    _node(dag, "Late appendix to the notebook.", [_ts(late_day, 20)])
    maintain()

    # Exercise session-reset retention for just one part of the store.
    reset_scope = "generated-reset"
    reset_days = days[23:25]
    stamps = [_ts(day) for day in reset_days]
    children = [_node(dag, "Notes before reset.", [stamp], scope=reset_scope) for stamp in stamps]
    _node(dag, "Retained notes from before reset.", stamps, scope=reset_scope, depth=1, children=children)
    maintain(reset_scope)
    clock.current += timedelta(hours=2)
    assert dag.delete_below_depth(reset_scope, 1) == 2
    maintain(reset_scope)

    engine = SimpleNamespace(
        _dag=dag, _config=config, current_session_id=SCOPE, _summary_circuit_breaker=None,
        _rollup_spend_guard=None, try_acquire_rollup_operator_lease=lambda scope: scope,
        release_rollup_operator_lease=lambda _: None,
    )
    rebuild = _rollups_rebuild_text(["all", late_day.isoformat()], engine)

    # These are outside November so the reader also has a completed month to return.
    for day, source in zip(
        (date(2026, 12, n) for n in (4, 5, 6)),
        ("Unusable reply. " * 24, "Build raises.", "Size refusal. " * 24),
        strict=True,
    ):
        _node(dag, source, [_ts(day)])
    maintain()

    responses = {
        period: recent.lcm_recent({"period": period}, engine=engine)
        for period in (f"date:{late_day}", "week:2026-W46", "month:2026-11")
    }
    data = {}
    for table, order in (
        ("lcm_rollups", "rollup_id"),
        ("lcm_rollup_sources", "rollup_id, node_id"),
        ("lcm_rollup_state", "period_kind, scope"),
    ):
        data[table] = [dict(row) for row in store.connection.execute(f"SELECT * FROM {table} ORDER BY {order}")]
    for row in data["lcm_rollups"]:
        del row["lease_nonce"]
    data.update(
        metadata=dict(store.connection.execute("SELECT key, value FROM metadata ORDER BY key")),
        requests=requests, recent=responses, rebuild=rebuild,
    )
    # From main 60074119f. Dump both trees with MAIN_COPY and BRANCH_TREE set to their roots:
    # for tree in "$MAIN_COPY" "$BRANCH_TREE"; do LCMX_DUMP_3666=1 PYTHONPATH="$tree" python -P -m pytest -qs "$tree/tests/test_issue_3666_rollup_first_level.py::test_off_equals_main_over_a_month"; done
    if os.getenv("LCMX_DUMP_3666"):
        print("\n3666 SNAPSHOT\n" + json.dumps(data, sort_keys=True, indent=2) + "\nEND 3666 SNAPSHOT", flush=True)

    assert data["metadata"] == {
        "fts_integrity_checked_at:messages_fts": "1796644800.0",
        "fts_integrity_checked_at:nodes_fts": "1796644800.0",
        "fts_stem_state": "ready",
        **({"fts_tri_state": "ready"} if db_bootstrap.trigram_supported() else {}),
        "rollup_first_level_store": "1",
        "schema_version": "5",
    }
    rollups = {(row["scope"], row["period_kind"], row["period_start"]): row for row in data["lcm_rollups"]}
    assert (SCOPE, "day", SATURDAY.isoformat()) not in rollups
    assert rollups[SCOPE, "month", MONTH.isoformat()]["summary"] == "Generated account 49."
    assert [
        (row["status"], row["error"])
        for day in ("2026-12-04", "2026-12-05", "2026-12-06")
        for row in (rollups[SCOPE, "day", day],)
    ] == [
        ("stale", "incomplete: summary at level 3; not stored"),
        ("failed", "RuntimeError: generated build failure"),
        ("stale", "incomplete: input does not fit the summary model's context window; parked until its sources change"),
    ]
    # Since #3778 a prompt names at most half of its source. Main named half of the output limit, which did not change:
    # with that number put back, every request must still be main's, byte for byte.
    shorter = 0
    for request in requests:
        named, main_named = int(re.search(r"(?:Target ~|Maximum )(\d+) tokens", request["prompt"])[1]), request["max_tokens"] // 2
        assert named <= main_named
        shorter += named < main_named
        request["prompt"] = re.sub(r"(Target ~|Maximum )\d+ tokens", rf"\g<1>{main_named} tokens", request["prompt"], count=1)
    assert shorter
    digests = {
        name: hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        for name, value in data.items() if name != "metadata"
    }
    assert digests == {
        "lcm_rollups": "04b9e15080cd063d351732d50bf8930f9f6f8e44668dc0526ddd5132918201a4",
        "lcm_rollup_sources": "33a8bfa5c4f461e646de64d3f751676200820e6eb84c62d79a8856e793c758e1",
        "lcm_rollup_state": "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
        "requests": "2235d2cd347fe4550f9427c8f02e4b25ddee8d5d56dbdf56f8bcbe7ec8c1e7d6",
        "recent": "33179d113a8f81c6b653d699ab99f5dff59c895ea017e1d453a5ce1e5f003191",
        "rebuild": "c364546af99916cb1f1f784d507634ca7d92084238671ed3a52fa6149dd89cd6",
    }


def test_01_four_day_parent_is_never_an_input(parts):
    _, dag, _, _ = parts
    days = [MONDAY + timedelta(days=n) for n in range(4)]
    stamps = [_ts(day) for day in days]
    ids = [_node(dag, f"Leaf account {n}.", [stamp]) for n, stamp in enumerate(stamps)]
    _node(dag, "Merged account.", stamps, depth=1, children=ids)
    model = Model()
    for day, leaf in zip(days, ids):
        row = _build(parts, build_day, day, model)
        assert row["source_node_ids"] == [leaf]
        assert "Merged account" not in model.requests[-1]
        assert row["source_fingerprint"].startswith("first:")
    with dag.connection:
        dag.connection.execute("DELETE FROM summary_nodes WHERE node_id = ?", (ids[0],))
    for day in days:
        assert _build(parts, build_day, day, model) is None
        assert f"unresolved day {day}" in _row(parts, "day", day)["error"]
    assert len(model.requests) == 4


def test_undated_relative_words_do_not_defer_rollups(parts):
    _, dag, _, _ = parts
    _node(dag, "Parser work.", [_ts(MONDAY)])
    model = Model("The parser now handles quotes. Today we checked the behavior currently in use.")
    for build in (build_day, build_week, build_month):
        _build(parts, build, MONTH if build is build_month else MONDAY, model)
    for kind, day in (("day", MONDAY), ("week", MONDAY), ("month", MONTH)):
        row = _row(parts, kind, day)
        assert row["status"] == "ready" and row["summary"] == model.answer
    assert len(model.requests) == 3


def test_02_midnight_headers_and_date_policy(parts, monkeypatch):
    _, dag, config, _ = parts
    config.summary_model = "stub"
    stamps = [_ts(FRIDAY, 23), _ts(SATURDAY, 0), _ts(SATURDAY, 1)]
    leaf = _node(dag, "2026-11-06: Earlier decision. Today we shipped.", stamps)
    prompts = []

    def provider(prompt, *args, **kwargs):
        prompts.append(prompt)
        if len(prompts) % 2:
            escalation._summary_call.error = RuntimeError("maximum context length exceeded")
            return None
        return "2026-11-06: Earlier decision."

    monkeypatch.setattr(escalation, "_call_llm_for_summary", provider)
    for day, count in [(FRIDAY, 1), (SATURDAY, 2)]:
        assert _build(parts, build_day, day, None)["status"] == "ready"
        for prompt in prompts[-2:]:
            assert f"[Summary node {leaf}]\nUTC messages on this day: {day}T" in prompt
            assert f":00:00+00:00 ({count})\n" in prompt and "whole UTC range" not in prompt
            assert "unless dated evidence places it on the target day" in prompt
            assert "Preserve dates already stated in the source exactly as stated" in prompt
            assert "Write the date (YYYY-MM-DD) instead of 'today', 'now', or 'currently'." in prompt
    assert len(prompts) == 4


def test_03_verbatim_level_three_is_deferred(parts):
    _, dag, _, _ = parts
    _node(dag, "A short source.", [_ts(MONDAY)])
    model = Model(lambda text, _: (text, 3))
    assert _build(parts, build_day, MONDAY, model) is None
    row = _row(parts, "day", MONDAY)
    assert row["summary"] is None and "copied rollup input" in row["error"]
    assert len(model.requests) == 1


def test_04_empty_saturday_converges(parts, monkeypatch):
    _, dag, config, clock = parts
    clock.current = datetime(2026, 11, 16, tzinfo=timezone.utc)
    stamps = [_ts(FRIDAY), _ts(SUNDAY)]
    leaf = _node(dag, "Two dated events.", stamps)
    _node(dag, "Merged weekend.", stamps, depth=1, children=[leaf])
    model = Model()
    seeds = []
    seed_missing = RollupStore.seed_missing

    def record_seeds(store, targets):
        seeds.extend(targets)
        seed_missing(store, targets)

    monkeypatch.setattr(RollupStore, "seed_missing", record_seeds)
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", model)
    counts = [
        run_rollup_maintenance(dag, config, SCOPE, seed=(("day", SATURDAY.isoformat()),))
        for _ in range(10)
    ]
    assert counts == [2, 1] + [0] * 8
    assert ("day", SATURDAY.isoformat(), SCOPE) not in seeds
    assert _row(parts, "day", SATURDAY) is None
    row = _row(parts, "week", MONDAY)
    assert row["source_node_ids"] == [leaf]
    assert model.requests[-1] == f"[Day {FRIDAY} (UTC)]\nDated account.\n\n[Day {SUNDAY} (UTC)]\nDated account."
    assert len(model.requests) == 3


def test_05_changed_day_text_propagates_once(parts, monkeypatch):
    _, dag, config, clock = parts
    leaf = _node(dag, "Historical leaf.", [_ts(MONDAY)])
    model = Model()
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", model)
    assert [run_rollup_maintenance(dag, config, SCOPE) for _ in range(3)] == [2, 1, 0]
    old = _row(parts, "day", MONDAY)
    rewritten = _build(parts, build_day, MONDAY, Model("A changed daily account."))
    assert rewritten["source_node_ids"] == [leaf]
    assert rewritten["source_fingerprint"] == old["source_fingerprint"]
    clock.current += timedelta(hours=2)
    model.answer = "Updated aggregate account."
    assert [run_rollup_maintenance(dag, config, SCOPE) for _ in range(10)] == [2] + [0] * 9
    assert model.requests[-2] == f"[Day {MONDAY} (UTC)]\nA changed daily account."
    assert model.requests[-1] == f"[Week {MONDAY} (UTC)]\nUpdated aggregate account."
    assert len(model.requests) == 5


def test_republishing_week_alone_withdraws_its_month(parts):
    _, dag, _, _ = parts
    _node(dag, "Historical leaf.", [_ts(MONDAY)])
    _build(parts, build_day, MONDAY, Model())
    _build(parts, build_week, MONDAY, Model("Original weekly account."))
    assert _build(parts, build_month, MONTH, Model())["status"] == "ready"

    _build(parts, build_week, MONDAY, Model("Rewritten weekly account."))
    assert _row(parts, "day", MONDAY)["status"] == "ready"
    assert _row(parts, "month", MONTH)["status"] == "stale"
    model = Model()
    assert _build(parts, build_month, MONTH, model)["status"] == "ready"
    assert model.requests == [f"[Week {MONDAY} (UTC)]\nRewritten weekly account."]


def test_old_form_and_missing_day_have_distinct_errors(parts):
    _, dag, config, _ = parts
    for day in (MONDAY, FRIDAY):
        _node(dag, "Historical leaf.", [_ts(day)])
    config.rollup_from_first_level = False
    assert _build(parts, build_day, MONDAY, Model())["status"] == "ready"
    config.rollup_from_first_level = True
    model = Model()
    assert _build(parts, build_week, MONDAY, model) is None
    assert _row(parts, "week", MONDAY)["error"] == f"incomplete: old-form day {MONDAY}, rebuild it, day {FRIDAY}"
    assert model.requests == []


def test_operator_guide_explains_rebuild_withdrawal():
    guide = (Path(__file__).resolve().parents[1] / "docs/operator-guide.md").read_text()
    assert (
        "With `LCM_ROLLUP_FROM_FIRST_LEVEL` enabled, rebuilding a day withdraws the old "
        "rows of its week and month until all their days "
        "can be built the new way."
    ) in " ".join(guide.split())


def test_06_month_waits_for_parked_and_old_days_then_uses_whole_weeks(parts):
    store, dag, config, _ = parts
    model = Model()
    days = [MONTH, MONDAY, FRIDAY, LAST]
    ids = [_node(dag, f"Source {day}.", [_ts(day)]) for day in days]
    assert [_build(parts, build_day, day, model) is not None for day in (MONTH, LAST)] == [True, True]
    store.park_refused(store.upsert_building("day", MONDAY.isoformat(), SCOPE), "parked", "parked:digest")
    config.rollup_from_first_level = False
    _build(parts, build_day, FRIDAY, model)
    config.rollup_from_first_level = True
    with store.connection:
        store.connection.execute("DELETE FROM lcm_rollups WHERE period_kind = 'week' AND period_start = ?",
                                 (MONDAY.isoformat(),))
    assert _build(parts, build_month, MONTH, model) is None
    blocked = _row(parts, "month", MONTH)
    assert str(MONDAY) in blocked["error"] and str(FRIDAY) in blocked["error"]
    assert _row(parts, "week", MONDAY)["status"] == "stale"
    for day in (MONDAY, FRIDAY):
        _build(parts, build_day, day, model)
    _build(parts, build_week, MONDAY, Model("Weekly account."))
    row = _build(parts, build_month, MONTH, model)
    assert row["source_node_ids"] == ids
    assert model.requests[-1].split("\n\n") == [
        f"[Day {MONTH} (UTC)]\nDated account.",
        f"[Week {MONDAY} (UTC)]\nWeekly account.",
        f"[Day {LAST} (UTC)]\nDated account.",
    ]
    _build(parts, build_week, LAST, model)
    assert _row(parts, "month", MONTH)["status"] == "ready"


@pytest.mark.parametrize("interrupt", [False, True])
def test_07_changed_timestamp_or_interrupted_publication(parts, monkeypatch, interrupt):
    store, dag, _, clock = parts
    _node(dag, "Timestamped material.", [_ts(MONDAY)])

    def move_time(text, kwargs):
        with dag.connection:
            dag.connection.execute("UPDATE messages SET timestamp = ?", (_ts(MONDAY, 17),))
        return "Dated account.", 1

    if interrupt:
        def stop(*args, **kwargs):
            raise KeyboardInterrupt

        with monkeypatch.context() as patch:
            patch.setattr(store, "mark_ready", stop)
            with pytest.raises(KeyboardInterrupt):
                _build(parts, build_day, MONDAY, Model(move_time))
        assert _row(parts, "day", MONDAY)["status"] == "building"
        clock.current += timedelta(hours=1)
        assert store.reclaim_stale_building() == 1
    else:
        _build(parts, build_day, MONDAY, Model(move_time))
    assert _row(parts, "day", MONDAY)["status"] == "stale"
    next_model = Model()
    assert _build(parts, build_day, MONDAY, next_model)["status"] == "ready"
    assert f"{MONDAY}T17:00:00+00:00" in next_model.requests[0]


def test_07_restore_rechecks_header_before_publication(parts, monkeypatch):
    store, dag, _, clock = parts
    _node(dag, "Timestamped material.", [_ts(MONDAY)])
    _build(parts, build_day, MONDAY, Model())
    store.mark_stale_for_day(MONDAY, SCOPE)
    clock.current += timedelta(hours=2)
    publish = store.mark_ready

    def move_time_then_publish(*args, **kwargs):
        with dag.connection:
            dag.connection.execute("UPDATE messages SET timestamp = ?", (_ts(MONDAY, 17),))
        return publish(*args, **kwargs)

    monkeypatch.setattr(store, "mark_ready", move_time_then_publish)
    model = Model()
    _build(parts, build_day, MONDAY, model, attempt_cutoff=clock.current.isoformat())
    assert _row(parts, "day", MONDAY)["status"] == "stale"
    assert "input changed during build" in _row(parts, "day", MONDAY)["error"]
    assert model.requests == []


def test_changed_timestamp_before_restore_changes_fingerprint(parts):
    store, dag, _, clock = parts
    _node(dag, "Timestamped material.", [_ts(MONDAY)])
    old = _build(parts, build_day, MONDAY, Model())
    store.mark_stale_for_day(MONDAY, SCOPE)
    clock.current += timedelta(hours=2)
    with dag.connection:
        dag.connection.execute("UPDATE messages SET timestamp = ?", (_ts(MONDAY, 17),))

    model = Model("Account with updated dates.")
    row = _build(parts, build_day, MONDAY, model, attempt_cutoff=clock.current.isoformat())
    assert row["status"] == "ready"
    assert row["source_fingerprint"] != old["source_fingerprint"]
    assert row["summary"] == model.answer
    assert len(model.requests) == 1 and f"{MONDAY}T17:00:00+00:00" in model.requests[0]


def test_07_aggregate_rechecks_actual_child_text(parts):
    store, dag, _, _ = parts
    _node(dag, "Dated source.", [_ts(MONDAY)])
    _build(parts, build_day, MONDAY, Model())

    def change_daily_text(text, kwargs):
        with store.connection:
            store.connection.execute("UPDATE lcm_rollups SET summary = 'New text.' WHERE period_kind = 'day'")
        return "Dated aggregate.", 1

    _build(parts, build_week, MONDAY, Model(change_daily_text))
    assert _row(parts, "week", MONDAY)["status"] == "stale"
    assert "input changed during build" in _row(parts, "week", MONDAY)["error"]


def test_08_size_refusal_parks_day_and_month_and_allows_recovery(parts, monkeypatch):
    store, dag, config, _ = parts
    config.summary_model = "stub"
    config.rollup_daily_max_tokens = 20
    config.rollup_aggregate_max_tokens = 30
    source = "Many details of the historical plan and its milestones. " * 120
    _node(dag, source, [_ts(MONTH)])
    calls = []

    def provider(prompt, *args, **kwargs):
        calls.append(prompt)
        escalation._summary_call.error = RuntimeError("maximum context length exceeded")
        return None

    monkeypatch.setattr(escalation, "_call_llm_for_summary", provider)
    assert _build(parts, build_day, MONTH, None) is None
    assert _row(parts, "day", MONTH)["source_fingerprint"].startswith("parked:")
    assert len(calls) == 2
    _build(parts, build_day, MONTH, Model())
    with store.connection:
        store.connection.execute(
            "UPDATE lcm_rollups SET summary = ? WHERE period_kind = 'day'", (source,),
        )
    assert _build(parts, build_month, MONTH, None) is None
    assert _row(parts, "month", MONTH)["source_fingerprint"].startswith("parked:")
    assert len(calls) == 4 and f"[Day {MONTH} (UTC)]" in calls[-1]
    assert _build(parts, build_month, MONTH, Model())["status"] == "ready"


def test_08_november_request_is_bounded_by_six_children(parts, monkeypatch):
    _, dag, config, _ = parts
    week_starts = [MONDAY + timedelta(weeks=n) for n in range(4)]
    daily = "day " * (config.rollup_daily_max_tokens - 1)
    weekly = "arc " * (config.rollup_aggregate_max_tokens - 1)
    for day in [MONTH, *week_starts, LAST]:
        _node(dag, "Short raw leaf summary.", [_ts(day)])
        _build(parts, build_day, day, Model(daily if day in (MONTH, LAST) else "Dated daily."))
        if day in week_starts:
            _build(parts, build_week, day, Model(weekly))

    refusals = []

    def refuse(prompt, *args, **kwargs):
        refusals.append(prompt)
        escalation._summary_call.error = RuntimeError("maximum context length exceeded")
        return None

    config.summary_model = "stub"
    monkeypatch.setattr(escalation, "_call_llm_for_summary", refuse)
    assert _build(parts, build_month, MONTH, None) is None
    assert _row(parts, "month", MONTH)["source_fingerprint"].startswith("parked:")
    assert len(refusals) == 2
    model = Model()
    assert _build(parts, build_month, MONTH, model)["status"] == "ready"
    [request] = model.requests
    blocks = request.split("\n\n")
    assert [block.splitlines()[0] for block in blocks] == [
        f"[Day {MONTH} (UTC)]", *[f"[Week {start} (UTC)]" for start in week_starts],
        f"[Day {LAST} (UTC)]",
    ]
    assert "Short raw leaf summary" not in request
    payload_cap = 2 * config.rollup_daily_max_tokens + 4 * config.rollup_aggregate_max_tokens
    assert sum(count_tokens(block.split("\n", 1)[1]) for block in blocks) <= payload_cap == 110_000


def test_09_off_preserves_frontier_prompt_fingerprint_and_reader(parts):
    store, dag, config, _ = parts
    config.rollup_from_first_level = False
    stamps = [_ts(FRIDAY), _ts(SUNDAY)]
    leaf = _node(dag, "Leaf summary.", stamps)
    body = "Canonical merged summary."
    merged = _node(dag, body, stamps, depth=1, children=[leaf])
    model = Model("Legacy daily text.")
    row = _build(parts, build_day, SATURDAY, model)
    assert model.requests == [f"[Summary node {merged}]\n{body}"]
    expected = json.dumps([[merged, hashlib.sha256(body.encode()).hexdigest()]], separators=(",", ":"))
    assert row["source_fingerprint"] == hashlib.sha256(expected.encode()).hexdigest()
    assert row["source_node_ids"] == [merged] and row["status"] == "ready"
    start = datetime.fromtimestamp(_ts(SATURDAY, 0), timezone.utc)
    saved, reason, lead = recent._rollup_for_interval(
        store.connection, SCOPE, "day", start, start + timedelta(days=1), [],
    )
    assert reason is None and lead == merged and saved["summary"] == "Legacy daily text."


def test_reset_leaves_an_unresolved_day(parts):
    _, dag, _, _ = parts
    stamps = [_ts(FRIDAY), _ts(SUNDAY)]
    leaf = _node(dag, "Leaf summary.", stamps)
    mid = _node(dag, "First merge.", stamps, depth=1, children=[leaf])
    _node(dag, "Surviving merge.", stamps, depth=2, children=[mid])
    assert dag.delete_below_depth(SCOPE, 2) == 2
    model = Model()
    assert _build(parts, build_day, SATURDAY, model) is None
    assert "unresolved day" in _row(parts, "day", SATURDAY)["error"]
    assert _build(parts, build_week, MONDAY, model) is None
    assert str(SATURDAY) in _row(parts, "week", MONDAY)["error"]
    assert model.requests == []


def test_outside_scope_child_does_not_make_an_empty_day_ready(parts):
    _, dag, _, _ = parts
    stamps = [_ts(FRIDAY), _ts(SUNDAY)]
    leaf = _node(dag, "Outside session text.", stamps, scope="other-generated-scope")
    _node(dag, "Cross-scope merged text.", stamps, depth=1, children=[leaf])
    model = Model()
    assert _build(parts, build_day, SATURDAY, model) is None
    assert "unresolved day" in _row(parts, "day", SATURDAY)["error"]
    assert model.requests == []


def test_reset_orphan_does_not_block_twelve_later_days(parts):
    store, dag, _, _ = parts
    old_days = [MONDAY + timedelta(days=n) for n in range(4)]
    stamps = [_ts(day) for day in old_days]
    old_leaves = [_node(dag, "Old material.", [stamp]) for stamp in stamps]
    mid = _node(dag, "Old first merge.", stamps, depth=1, children=old_leaves)
    orphan = _node(dag, "Orphaned second merge.", stamps, depth=2, children=[mid])
    assert dag.delete_below_depth(SCOPE, 2) == 5

    days = [MONDAY + timedelta(days=7 + n) for n in range(12)]
    new_stamps = [_ts(day) for day in days]
    leaves = [_node(dag, "Later material.", [stamp]) for stamp in new_stamps]
    mids = [
        _node(dag, "Later first merge.", new_stamps[i:i + 4], depth=1, children=leaves[i:i + 4])
        for i in (0, 4, 8)
    ]
    later = _node(dag, "Later second merge.", new_stamps, depth=2, children=mids)
    model = Model()
    for day in days:
        assert _build(parts, build_day, day, model)["status"] == "ready"
    _node(dag, "New top merge.", stamps + new_stamps, depth=3, children=[orphan, later])
    store.upsert_stale_many([("day", day.isoformat(), SCOPE) for day in days])
    for day, leaf in zip(days, leaves):
        row = _build(parts, build_day, day, model)
        assert row is not None and row["status"] == "ready" and row["source_node_ids"] == [leaf]
    for day in old_days:
        assert _build(parts, build_day, day, model) is None
        assert f"unresolved day {day}" in _row(parts, "day", day)["error"]
    assert len(model.requests) == 24


def test_outside_scope_child_does_not_block_an_intact_day(parts):
    _, dag, _, _ = parts
    outside = _node(dag, "Outside session text.", [_ts(MONDAY)], scope="other-generated-scope")
    inside = _node(dag, "In-scope evidence.", [_ts(FRIDAY)])
    _node(dag, "Cross-scope merged text.", [_ts(MONDAY), _ts(FRIDAY)], depth=1, children=[outside, inside])
    model = Model()
    assert _build(parts, build_day, MONDAY, model) is None
    assert f"unresolved day {MONDAY}" in _row(parts, "day", MONDAY)["error"]
    row = _build(parts, build_day, FRIDAY, model)
    assert row is not None and row["status"] == "ready" and row["source_node_ids"] == [inside]
    assert len(model.requests) == 1 and "Outside session text." not in model.requests[0]


@pytest.mark.parametrize("earliest, latest", [(True, False), (False, True), (False, False)])
def test_missing_messages_use_known_span_or_creation_time(parts, earliest, latest):
    _, dag, _, _ = parts
    broken = _node(dag, "Missing message.", [_ts(MONDAY)])
    day = MONDAY if earliest or latest else FRIDAY
    other_day = FRIDAY if day == MONDAY else MONDAY
    intact = _node(dag, "Intact evidence.", [_ts(other_day)])
    with dag.connection:
        dag.connection.execute("DELETE FROM messages WHERE content = 'Missing message.'")
        dag.connection.execute(
            "UPDATE summary_nodes SET earliest_at = ?, latest_at = ?, created_at = ? WHERE node_id = ?",
            (_ts(MONDAY) if earliest else None, _ts(MONDAY) if latest else None, _ts(FRIDAY), broken),
        )
    model = Model()
    assert _build(parts, build_day, day, model) is None
    assert f"unresolved day {day}" in _row(parts, "day", day)["error"]
    row = _build(parts, build_day, other_day, model)
    assert row is not None and row["source_node_ids"] == [intact]


def test_mode_switches_do_not_trigger_endless_builds(parts, monkeypatch):
    store, dag, config, clock = parts
    _node(dag, "Historical leaf.", [_ts(MONDAY)])
    model = Model()
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", model)
    for phase, enabled in enumerate((True, False, True)):
        config.rollup_from_first_level = enabled
        if phase:
            assert run_rollup_maintenance(dag, config, SCOPE) == 0
            store.mark_stale_for_day(MONDAY, SCOPE)
            clock.current += timedelta(hours=2)
        assert [run_rollup_maintenance(dag, config, SCOPE) for _ in range(10)] == [2, 1] + [0] * 8
        row = _row(parts, "day", MONDAY)
        assert row["source_fingerprint"].startswith("first:") == enabled
    store.mark_stale_for_day(MONDAY, SCOPE)
    clock.current += timedelta(hours=2)
    assert [run_rollup_maintenance(dag, config, SCOPE) for _ in range(10)] == [0] * 10
    assert len(model.requests) == 9


@pytest.mark.parametrize("paged", [False, True])
def test_work_limit_never_publishes_partial_selection(parts, monkeypatch, paged):
    _, dag, config, _ = parts
    config.rollup_paged_read_enabled = paged
    monkeypatch.setattr(rollup_builder, "_FRONTIER_TOTAL_LIMIT" if paged else "_FRONTIER_WORK_LIMIT", 2)
    for n in range(3):
        _node(dag, f"Leaf {n}.", [_ts(MONDAY), _ts(FRIDAY)])
    model = Model()
    assert _build(parts, build_day, MONDAY, model) is None
    assert "daily sources exceed bounded work limit (2)" in _row(parts, "day", MONDAY)["error"]
    assert model.requests == []


def test_aggregate_work_limit_counts_lineage_across_days(parts, monkeypatch):
    _, dag, config, _ = parts
    config.rollup_paged_read_enabled = False
    monkeypatch.setattr(rollup_builder, "_FRONTIER_WORK_LIMIT", 2)
    for day in (MONDAY, FRIDAY):
        stamps = [_ts(day)]
        leaf = _node(dag, "First-level evidence.", stamps)
        _node(dag, "Merged evidence.", stamps, depth=1, children=[leaf])
        assert _build(parts, build_day, day, Model())["status"] == "ready"
    model = Model()
    assert _build(parts, build_week, MONDAY, model) is None
    row = _row(parts, "week", MONDAY)
    assert row["status"] == "failed" and "bounded work limit (2)" in row["error"]
    assert model.requests == []


def _retry_clock(parts, monkeypatch, model, hours=168):
    _, dag, config, clock = parts
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", model)
    started = clock.current
    for tick in range(hours * 6):
        clock.current = started + timedelta(minutes=10 * tick)
        run_rollup_maintenance(dag, config, SCOPE, after_compaction=True)


@pytest.mark.parametrize("kind", ["level3", "copied", "provider", "exception", "size", "changed"])
def test_retry_failure_over_seven_days(parts, monkeypatch, kind):
    store, dag, config, clock = parts
    config.summary_model = "stub"
    _node(dag, "Generated source.", [_ts(MONDAY)])
    calls, attempts, reads = [], [], []
    original = rollup_builder._first_day_input
    escalation_stub = escalation.summarize_with_escalation

    def select(*args, **kwargs):
        reads.append(clock.current)
        return original(*args, **kwargs)

    def provider(*args, **kwargs):
        calls.append(clock.current)
        escalation._summary_call.error = RuntimeError(
            "maximum context length exceeded" if kind == "size" else "provider unavailable"
        )
        return None

    def summarize(text, **kwargs):
        attempts.append(clock.current)
        if kind in {"size", "provider"}:
            return escalation_stub(text, **kwargs)
        calls.append(clock.current)
        if kind == "exception":
            raise ValueError("build failed")
        if kind == "changed":
            with dag.connection:
                dag.connection.execute("UPDATE messages SET timestamp = ?", (_ts(MONDAY, 17),))
            return "Dated account.", 1
        return (text, 1) if kind == "copied" else ("Last-resort output.", 3)

    monkeypatch.setattr(rollup_builder, "_first_day_input", select)
    monkeypatch.setattr(escalation, "_call_llm_for_summary", provider)
    if kind == "changed":
        # The input changes at publication, then returns to the same fingerprint
        # before the next maintenance pass.
        mark_ready = RollupStore.mark_ready

        def publish(self, *args, **kwargs):
            result = mark_ready(self, *args, **kwargs)
            with dag.connection:
                dag.connection.execute("UPDATE messages SET timestamp = ?", (_ts(MONDAY),))
            return result

        monkeypatch.setattr(RollupStore, "mark_ready", publish)
    started = clock.current
    _retry_clock(parts, monkeypatch, summarize)
    offsets = [(when - started).total_seconds() / 3600 for when in attempts]
    print(f"{kind}: {len(attempts)} attempts, {len(calls)} calls, {len(reads)} reads")
    if kind == "size":
        assert (offsets, len(calls), len(reads)) == ([0], 2, 1)
        assert _row(parts, "day", MONDAY)["source_fingerprint"].startswith("parked:")
    else:
        assert offsets == [0, 1, 3, 7, 15, 31, 55, 79, 103, 127, 151]
        assert len(calls) == (22 if kind == "provider" else 11)
        assert "next attempt" in _row(parts, "day", MONDAY)["error"]


def test_fresh_week_takes_priority_over_two_failed_days(parts, monkeypatch):
    store, dag, config, clock = parts
    days = [MONDAY, MONDAY + timedelta(days=7), MONDAY + timedelta(days=14)]
    for index, day in enumerate(days):
        _node(dag, f"Source {index}", [_ts(day)])
    _build(parts, build_day, days[0], Model())
    _build(parts, build_week, days[0], Model())
    store.seed_missing([("week", days[0].isoformat(), SCOPE)])
    with store.connection:
        store.connection.execute("UPDATE lcm_rollups SET status='stale' WHERE period_kind='week'")
    week = days[0]
    # Keep the week out of the first pass, which establishes the failed history.
    with store.connection:
        store.connection.execute("UPDATE lcm_rollups SET status='ready' WHERE period_kind='week'")
    model = Model(lambda text, _: ("Dated week.", 1) if "[Day " in text else ("Failed.", 3))
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", model)
    assert run_rollup_maintenance(dag, config, SCOPE) == 2
    with store.connection:
        store.connection.execute(
            "UPDATE lcm_rollups SET status='stale', built_at=NULL, source_fingerprint=NULL "
            "WHERE period_kind='week' AND period_start=?", (week.isoformat(),)
        )
    clock.current += timedelta(hours=1, minutes=10)
    model.requests.clear()
    run_rollup_maintenance(dag, config, SCOPE)
    print(f"first free pass: {len(model.requests)} calls, week {_row(parts, 'week', week)['status']}")
    assert _row(parts, "week", week)["status"] == "ready"
    assert len(model.requests) == 2 and model.requests[0].startswith("[Day ")


def test_provider_recovers_after_three_days(parts, monkeypatch):
    store, dag, config, clock = parts
    days = [MONDAY + timedelta(days=7 * index) for index in range(3)]
    for day in days:
        _node(dag, f"Source for {day}", [_ts(day)])
    started = clock.current
    recovered = started + timedelta(days=3)
    calls, success = [], []

    def model(text, **kwargs):
        calls.append(clock.current)
        if clock.current < recovered:
            return "Unavailable.", 3
        success.append(clock.current)
        return "Dated account.", 1

    _retry_clock(parts, monkeypatch, model, hours=96)
    failures = sum(when < recovered for when in calls)
    print(f"outage: {failures} failed calls, {len(success)} healthy calls")
    assert failures <= 21
    assert all(_row(parts, "day", day)["status"] == "ready" for day in days)
    assert all(_row(parts, "week", day)["status"] == "ready" for day in days)
    assert _row(parts, "month", MONTH)["status"] == "ready"
    assert max(success) < recovered + timedelta(hours=24)


def test_changed_input_and_operator_rebuild_reset_retry(parts, monkeypatch):
    store, dag, config, clock = parts
    _node(dag, "Generated source.", [_ts(MONDAY)])
    model = Model(lambda text, _: ("Unavailable.", 3))
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", model)
    run_rollup_maintenance(dag, config, SCOPE)
    clock.current += timedelta(hours=1)
    run_rollup_maintenance(dag, config, SCOPE)
    clock.current += timedelta(minutes=10)
    with dag.connection:
        dag.connection.execute("UPDATE messages SET timestamp = ?", (_ts(MONDAY, 17),))
    model.answer = "Dated account."
    run_rollup_maintenance(dag, config, SCOPE)
    assert _row(parts, "day", MONDAY)["status"] == "ready"
    assert len(model.requests) >= 3 and "T17:00:00+00:00" in model.requests[2]


@pytest.mark.parametrize(("child", "parent", "parent_date", "builder"), [
    ("day", "week", MONDAY, build_day),
    ("week", "month", MONTH, build_week),
])
@pytest.mark.parametrize("prior_wait", [False, True])
def test_parent_recovers_when_building_child_is_restored(
    parts, monkeypatch, child, parent, parent_date, builder, prior_wait,
):
    store, dag, config, clock = parts
    leaf = _node(dag, "First-level source.", [_ts(MONDAY)])
    model = Model()
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", model)
    for _ in range(3):
        run_rollup_maintenance(dag, config, SCOPE)
    assert _row(parts, parent, parent_date)["status"] == "ready"

    if child == "day":
        merged = _node(dag, "Merged source.", [_ts(MONDAY)], depth=1, children=(leaf,))
        with dag.connection:
            dag.connection.execute("UPDATE summary_nodes SET summary='Repaired.' WHERE node_id=?", (merged,))
        store.drain_invalidations(event_limit=256, day_budget=256)
    else:
        store.stale_aggregates_for_day(MONDAY, SCOPE)
    clock.current += timedelta(minutes=10)
    model.requests.clear()
    claim = RollupStore.upsert_building
    errors = []

    def claim_then_run_other_builder(self, kind, start, scope, **kwargs):
        token = claim(self, kind, start, scope, **kwargs)
        if self is store and kind == child:
            assert token is not None
            assert run_rollup_maintenance(dag, config, SCOPE) == 0
            row = _row(parts, parent, parent_date)
            assert row["status"] == "stale"
            errors.append(row["error"])
            if prior_wait:
                # Model a wait row persisted by the previous version.
                policy = rollup_builder._rollup_retry_policy(config)
                error = f"rollup-wait {row['generation']} {policy}\nincomplete: {child} {MONDAY}"
                with store.connection:
                    store.connection.execute(
                        "UPDATE lcm_rollups SET error=? WHERE rollup_id=?", (error, row["rollup_id"]),
                    )
        return token

    monkeypatch.setattr(RollupStore, "upsert_building", claim_then_run_other_builder)
    result = _build(parts, builder, MONDAY, model, attempt_cutoff=clock.current.isoformat())
    assert result is not None and result["status"] == "ready"
    assert errors and child in errors[0]
    if not prior_wait:
        assert not errors[0].startswith("rollup-wait ")
    clock.current += timedelta(minutes=10)
    assert run_rollup_maintenance(dag, config, SCOPE) == 0
    assert _row(parts, parent, parent_date)["status"] == "ready"
    assert model.requests == []


@pytest.mark.parametrize("fresh", [False, True])
def test_retry_slots_depend_on_fresh_work(parts, monkeypatch, fresh):
    _, dag, config, clock = parts
    config.rollup_builds_per_pass = 3
    model = Model(lambda text, _: ("Unavailable.", 3))
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", model)
    for offset in range(3):
        _node(dag, f"Old source {offset}.", [_ts(MONDAY + timedelta(days=offset))])
    assert run_rollup_maintenance(dag, config, SCOPE) == 3
    clock.current += timedelta(hours=1, minutes=10)
    if fresh:
        _node(dag, "Fresh source.", [_ts(FRIDAY)])
    model.requests.clear()
    model.answer = "Dated account."
    assert run_rollup_maintenance(dag, config, SCOPE) == (2 if fresh else 3)
    if fresh:
        assert "Fresh source." in model.requests[0]
        assert sum(_row(parts, "day", MONDAY + timedelta(days=n))["status"] == "ready" for n in range(3)) == 1


def test_full_candidate_window_and_quiet_pass(parts, monkeypatch):
    store, dag, config, clock = parts
    _node(dag, "Older, complete day.", [_ts(MONDAY)])
    _build(parts, build_day, MONDAY, Model())
    clock.current += timedelta(days=710)
    for offset in range(100):
        day = MONDAY + timedelta(weeks=offset + 1)
        _node(dag, "Unresolved.", [_ts(day)], depth=1, children=(999999,))
        store.mark_stale_for_day(day, SCOPE)
    model = Model()
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", model)
    run_rollup_maintenance(dag, config, SCOPE)
    ready = _row(parts, "week", MONDAY)["status"]
    statements = []
    dag.connection.set_trace_callback(statements.append)
    clock.current += timedelta(hours=2)
    try:
        quiet_calls = run_rollup_maintenance(dag, config, SCOPE)
    finally:
        dag.connection.set_trace_callback(None)
    membership_reads = sum("FROM summary_nodes" in sql for sql in statements)
    print(f"window: week {ready}, quiet calls {quiet_calls}, quiet source reads {membership_reads}")
    assert ready == "ready"
    assert quiet_calls == 0 and membership_reads == 0


@pytest.mark.parametrize("size_refusal", [False, True], ids=["copied-input", "size-refusal"])
def test_alternating_build_policies_are_bounded(parts, monkeypatch, size_refusal):
    _, dag, config, clock = parts
    config.summary_model = "generated-model-a"
    other = deepcopy(config)
    other.summary_model = "generated-model-b"
    _node(dag, "Generated source.", [_ts(MONDAY)])
    calls = []
    if size_refusal:
        def refuse(prompt, *args, **kwargs):
            calls.append(prompt)
            return SummaryAttempt(
                None, RuntimeError("maximum context length exceeded"), {}, "", SummaryTiming(0.0, None, False),
            )

        monkeypatch.setattr(escalation, "_invoke_summary_attempt", refuse)
    else:
        model = Model(lambda text, _: (text, 1))
        calls = model.requests
        monkeypatch.setattr(rollup_builder, "summarize_with_escalation", model)

    started = clock.current
    attempts = []
    for step in range(2 * 24 * 6):
        clock.current = started + timedelta(minutes=10 * step)
        run_rollup_maintenance(dag, (config, other)[step % 2], SCOPE)
        if _row(parts, "day", MONDAY)["built_at"] == clock.current.isoformat():
            attempts.append(clock.current)

    header = "rollup-wait " if size_refusal else "rollup-retry "
    assert _row(parts, "day", MONDAY)["error"].startswith(header)
    assert len(calls) == len(attempts) * (2 if size_refusal else 1)
    counts = f"{header.strip()}: {len(attempts)} attempts, {len(calls)} calls"
    print(counts)
    assert 1 < len(attempts) <= 48, counts
    assert all(b - a >= timedelta(hours=1) for a, b in zip(attempts, attempts[1:])), counts


@pytest.mark.parametrize("elapsed_minutes", [10, 70])
def test_model_change_is_due_after_an_hour(parts, monkeypatch, elapsed_minutes):
    _, dag, config, clock = parts
    config.summary_model = "old-model"
    _node(dag, "Generated source.", [_ts(MONDAY)])
    model = Model(lambda text, _: (text, 1))
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", model)
    assert run_rollup_maintenance(dag, config, SCOPE) == 1
    clock.current += timedelta(hours=1)
    assert run_rollup_maintenance(dag, config, SCOPE) == 1

    last_attempt = clock.current
    clock.current += timedelta(minutes=elapsed_minutes)
    config.summary_model = "new-model"
    if elapsed_minutes < 60:
        assert run_rollup_maintenance(dag, config, SCOPE) == 0
        clock.current = last_attempt + timedelta(hours=1)
    assert run_rollup_maintenance(dag, config, SCOPE) == 1
    assert _row(parts, "day", MONDAY)["error"].startswith("rollup-retry 1 ")
    assert len(model.requests) == 3


@pytest.mark.parametrize(("setting", "value"), [
    ("summary_model", "new-model"),
    ("summary_fallback_models", ["new-fallback"]),
    ("rollup_daily_max_tokens", 4_000),
])
def test_changed_build_policy_resets_retry(parts, monkeypatch, setting, value):
    _, dag, config, clock = parts
    _node(dag, "Generated source.", [_ts(MONDAY)])
    model = Model(lambda text, _: ("Unavailable.", 3))
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", model)
    assert run_rollup_maintenance(dag, config, SCOPE) == 1
    clock.current += timedelta(hours=1)
    assert run_rollup_maintenance(dag, config, SCOPE) == 1
    clock.current += timedelta(hours=1)
    setattr(config, setting, value)
    assert run_rollup_maintenance(dag, config, SCOPE) == 1
    assert _row(parts, "day", MONDAY)["error"].startswith("rollup-retry 1 ")


@pytest.mark.parametrize(("kind", "builder"), [("day", build_day), ("week", build_week)])
def test_rejected_restore_is_timed_and_returns_no_row(parts, monkeypatch, kind, builder):
    store, dag, _, clock = parts
    _node(dag, "Generated source.", [_ts(MONDAY)])
    assert _build(parts, build_day, MONDAY, Model())["status"] == "ready"
    assert _build(parts, builder, MONDAY, Model())["status"] == "ready"
    with store.connection:
        store.connection.execute("UPDATE lcm_rollups SET status='stale' WHERE period_kind=?", (kind,))
    publish = RollupStore.mark_ready

    def change_during_restore(self, *args, **kwargs):
        with dag.connection:
            if kind == "day":
                dag.connection.execute("UPDATE messages SET timestamp=?", (_ts(MONDAY, 17),))
            else:
                dag.connection.execute("UPDATE lcm_rollups SET summary='Changed daily account.' WHERE period_kind='day'")
        return publish(self, *args, **kwargs)

    monkeypatch.setattr(RollupStore, "mark_ready", change_during_restore)
    model = Model()
    result = _build(parts, builder, MONDAY, model, attempt_cutoff=clock.current.isoformat())
    row = _row(parts, kind, MONDAY)
    assert row["error"].startswith("rollup-retry 1 ")
    assert result is None
    assert model.requests == []


@pytest.mark.parametrize("kind", ["day", "week"])
def test_rejected_publication_is_not_reported_built(parts, monkeypatch, kind):
    _, dag, config, _ = parts
    config.rollup_builds_per_pass = 1
    _node(dag, "Generated source.", [_ts(MONDAY)])
    if kind == "week":
        assert _build(parts, build_day, MONDAY, Model())["status"] == "ready"

    def change_input(text, _):
        with dag.connection:
            if kind == "day":
                dag.connection.execute("UPDATE messages SET timestamp=?", (_ts(MONDAY, 17),))
            else:
                dag.connection.execute("UPDATE lcm_rollups SET summary='Changed daily account.' WHERE period_kind='day'")
        return "Dated account.", 1

    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", Model(change_input))
    usage = []
    assert run_rollup_maintenance(dag, config, SCOPE, usage=usage) == 1
    assert _row(parts, kind, MONDAY)["status"] == "stale"
    assert [(row["kind"], row["built"]) for row in usage] == [(kind, "no")]


def test_rebuild_withdraws_month_before_attempting_whole_week(parts, monkeypatch):
    _, dag, config, clock = parts
    _node(dag, "Generated source.", [_ts(MONDAY)])
    for fn, day in ((build_day, MONDAY), (build_week, MONDAY), (build_month, MONTH)):
        assert _build(parts, fn, day, Model())["status"] == "ready"

    def fail_week(text, _):
        assert text.startswith("[Day ")
        return "Unavailable.", 3

    model = Model(fail_week)
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", model)
    monkeypatch.setattr(recent, "datetime", clock)
    config.temporal_rollups_enabled = True
    engine = SimpleNamespace(
        _dag=dag, _config=config, current_session_id=SCOPE, _summary_circuit_breaker=None,
        _rollup_spend_guard=None, try_acquire_rollup_operator_lease=lambda scope: scope,
        release_rollup_operator_lease=lambda _: None,
    )
    month_id = _row(parts, "month", MONTH)["rollup_id"]

    def served_rollup_ids():
        payload = json.loads(recent.lcm_recent({"period": "month:2026-11"}, engine=engine))
        return {section["rollup_id"] for section in payload["sections"] if "rollup_id" in section}

    assert month_id in served_rollup_ids()
    _rollups_rebuild_text(["week", MONDAY.isoformat()], engine)
    assert len(model.requests) == 1
    assert _row(parts, "week", MONDAY)["status"] != "ready"
    assert _row(parts, "month", MONTH)["status"] == "stale"
    assert month_id not in served_rollup_ids()


@pytest.mark.parametrize("retry_kind", ["day", "week"])
def test_retry_publication_requests_one_follow_up(parts, monkeypatch, retry_kind):
    _, dag, config, clock = parts
    _node(dag, "Generated source.", [_ts(MONDAY)])
    if retry_kind == "week":
        assert _build(parts, build_day, MONDAY, Model())["status"] == "ready"

    model = Model(lambda text, _: ("Unavailable.", 3))
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", model)
    assert run_rollup_maintenance(dag, config, SCOPE) == 1
    clock.current += timedelta(hours=1)
    model.answer = "Dated account."
    passes = [False]
    for continuation in passes:
        assert len(passes) <= 2
        run_rollup_maintenance(
            dag, config, SCOPE, after_compaction=True, continuation=continuation,
            on_catchup_remaining=lambda: passes.append(True),
        )
    assert passes == [False, True]
    assert _row(parts, "week", MONDAY)["status"] == "ready"
    assert _row(parts, "month", MONTH)["status"] == "ready"


def test_late_summary_adds_previously_uncovered_day_to_week(parts, monkeypatch):
    _, dag, config, clock = parts
    _node(dag, "Monday source.", [_ts(MONDAY)])
    stamp = _ts(FRIDAY)
    with dag.connection:
        message = dag.connection.execute(
            "INSERT INTO messages(session_id, role, content, timestamp) VALUES (?, 'user', ?, ?)",
            (SCOPE, "Friday note.", stamp),
        ).lastrowid
    model = Model()
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", model)
    for _ in range(3):
        run_rollup_maintenance(dag, config, SCOPE)
    assert _row(parts, "day", FRIDAY) is None
    week = _row(parts, "week", MONDAY)
    assert week["status"] == "ready"

    dag.add_node(SummaryNode(
        session_id=SCOPE, depth=0, summary="Friday source.", token_count=4,
        source_token_count=4, source_ids=[message], source_type="messages",
        created_at=stamp, earliest_at=stamp, latest_at=stamp,
    ))
    clock.current += timedelta(hours=1)
    model.requests.clear()
    for _ in range(3):
        run_rollup_maintenance(dag, config, SCOPE)
    assert _row(parts, "day", FRIDAY)["status"] == "ready"
    rebuilt = _row(parts, "week", MONDAY)
    assert rebuilt["status"] == "ready" and rebuilt["source_fingerprint"] != week["source_fingerprint"]
    assert any("[Day 2026-11-06 (UTC)]" in text for text in model.requests)
